//! Draftless speculative generation loop, `NgramSessionCache`,
//! and batched verification with KV cache truncation and KDA recurrent anchor rollback (`L110.E.1`).

use std::collections::HashMap;

use flm_common::Result;
use flm_model::{
    model::LayerState,
    modules::{
        kda::{KdaConvState, KdaRecurrentState},
        mla::MlaKvEntry,
    },
};

use crate::{speculative::SpeculativeMetrics, state::SessionState};

/// Total byte footprint of [`NgramSessionCache`] (`64 KiB` L1-resident table).
pub const NGRAM_SESSION_CACHE_BYTES: usize = 65_536;

/// Number of 64-bit (`8 B`) hash buckets in [`NgramSessionCache`] (`8,192 * 8 B = 65,536 B`).
pub const NGRAM_SESSION_CACHE_BUCKETS: usize = 8192;

/// Default maximum draft continuation tokens per verification round (`K = 6`).
pub const DEFAULT_SPECULATIVE_MAX_DRAFT_TOKENS: usize = 6;

/// Default maximum `Class S` expert `miss_mask` popcount before capping draft depth $k$.
pub const DEFAULT_CLASS_S_MAX_MISS_POPCOUNT: u32 = 12;

/// Tag bit distinguishing 3-gram keys from 2-gram keys inside [`NgramSessionCache`].
const TRIGRAM_KEY_TAG: u32 = 0x8000_0000;

/// Empty bucket sentinel (`u64::MAX`) in [`NgramSessionCache`].
const EMPTY_BUCKET_SENTINEL: u64 = u64::MAX;

/// FNV-1a / Fibonacci mixing constant for 32-bit token IDs.
const HASH_MIX_PRIME_A: u32 = 0x9E37_79B9;
/// Secondary mixing prime for 3-gram hashing.
const HASH_MIX_PRIME_B: u32 = 0x85EB_CA6B;
/// Tertiary mixing prime for avalanche finalization.
const HASH_MIX_PRIME_C: u32 = 0xC2B2_AE35;

#[inline]
const fn mix_2gram(t0: u32, t1: u32) -> u32 {
    let mut h = t0.wrapping_mul(HASH_MIX_PRIME_A) ^ t1.wrapping_mul(HASH_MIX_PRIME_B);
    h ^= h >> 16;
    h = h.wrapping_mul(HASH_MIX_PRIME_C);
    h ^= h >> 13;
    h & !TRIGRAM_KEY_TAG
}

#[inline]
const fn mix_3gram(t0: u32, t1: u32, t2: u32) -> u32 {
    let mut h = t0
        .wrapping_mul(HASH_MIX_PRIME_A)
        .wrapping_add(t1.wrapping_mul(HASH_MIX_PRIME_B))
        ^ t2.wrapping_mul(HASH_MIX_PRIME_C);
    h ^= h >> 16;
    h = h.wrapping_mul(HASH_MIX_PRIME_B);
    h ^= h >> 13;
    h | TRIGRAM_KEY_TAG
}

/// `64 KiB` L1-resident hash-table (`common/ngram-mod.cpp` style) tracking 2-gram and 3-gram
/// token transitions across the active session (`L110.E.1`).
///
/// Stores `8,192` packed `u64` entries (`high 32 bits = key signature`, `low 32 bits = next_token`),
/// occupying `65,536` bytes (`64 KiB`) with zero dynamic allocations during lookup or update.
#[derive(Clone)]
pub struct NgramSessionCache {
    pub(crate) entries: Box<[u64]>,
    pub(crate) populated_entries: usize,
    observed_tokens: Vec<u32>,
    total_insertions: u64,
}

impl std::fmt::Debug for NgramSessionCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NgramSessionCache")
            .field("byte_footprint", &self.byte_footprint())
            .field("populated_entries", &self.populated_entries)
            .finish_non_exhaustive()
    }
}

impl Default for NgramSessionCache {
    fn default() -> Self {
        Self::new()
    }
}

impl NgramSessionCache {
    /// Allocate a new zero-overhead `64 KiB` L1-resident [`NgramSessionCache`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            entries: vec![EMPTY_BUCKET_SENTINEL; NGRAM_SESSION_CACHE_BUCKETS].into_boxed_slice(),
            populated_entries: 0,
            observed_tokens: Vec::new(),
            total_insertions: 0,
        }
    }

    /// Exact byte size of the backing hash table (`65,536` bytes = `64 KiB`).
    #[must_use]
    pub const fn byte_footprint(&self) -> usize {
        NGRAM_SESSION_CACHE_BYTES
    }

    /// Number of buckets currently populated with a 2-gram or 3-gram transition.
    #[must_use]
    pub const fn populated_entries(&self) -> usize {
        self.populated_entries
    }

    /// Cumulative number of 2-gram and 3-gram bucket writes performed since creation or [`Self::clear`] (`L174.C.1`).
    #[must_use]
    pub const fn total_insertions(&self) -> u64 {
        self.total_insertions
    }

    /// Clear all recorded 2-gram and 3-gram transitions in $O(1)$ cache-line fills.
    pub fn clear(&mut self) {
        self.entries.fill(EMPTY_BUCKET_SENTINEL);
        self.populated_entries = 0;
        self.observed_tokens.clear();
        self.total_insertions = 0;
    }

    #[inline]
    fn insert_packed(&mut self, sig: u32, next_token: u32) {
        let idx = (sig as usize) & (NGRAM_SESSION_CACHE_BUCKETS - 1);
        let packed = (u64::from(sig) << 32) | u64::from(next_token);
        if let Some(slot) = self.entries.get_mut(idx) {
            if *slot == EMPTY_BUCKET_SENTINEL {
                self.populated_entries = self.populated_entries.saturating_add(1);
            }
            *slot = packed;
            self.total_insertions = self.total_insertions.saturating_add(1);
        }
    }

    #[inline]
    fn lookup_packed(&self, sig: u32) -> Option<u32> {
        let idx = (sig as usize) & (NGRAM_SESSION_CACHE_BUCKETS - 1);
        let packed = *self.entries.get(idx)?;
        if packed == EMPTY_BUCKET_SENTINEL {
            return None;
        }
        let stored_sig = (packed >> 32) as u32;
        if stored_sig == sig {
            let token = (packed & 0xFFFF_FFFF) as u32;
            Some(token)
        } else {
            None
        }
    }

    /// Record a 2-gram transition `(t0, t1) -> next_token`.
    pub fn insert_2gram(&mut self, t0: u32, t1: u32, next_token: u32) {
        self.insert_packed(mix_2gram(t0, t1), next_token);
    }

    /// Record a 3-gram transition `(t0, t1, t2) -> next_token`.
    pub fn insert_3gram(&mut self, t0: u32, t1: u32, t2: u32, next_token: u32) {
        self.insert_packed(mix_3gram(t0, t1, t2), next_token);
    }

    /// Query a 2-gram transition `(t0, t1) -> next_token`.
    #[must_use]
    pub fn lookup_2gram(&self, t0: u32, t1: u32) -> Option<u32> {
        self.lookup_packed(mix_2gram(t0, t1))
    }

    /// Query a 3-gram transition `(t0, t1, t2) -> next_token`.
    #[must_use]
    pub fn lookup_3gram(&self, t0: u32, t1: u32, t2: u32) -> Option<u32> {
        self.lookup_packed(mix_3gram(t0, t1, t2))
    }

    /// Ingest all 2-gram and 3-gram transitions from a token sequence `tokens`, fast-pathing
    /// prefix extensions (`tokens.starts_with(&self.observed_tokens)`) in $O(\Delta)$ tail time (`L174.C.1`).
    pub fn observe_sequence(&mut self, tokens: &[u32]) {
        if !self.observed_tokens.is_empty() && tokens.starts_with(&self.observed_tokens) {
            let prev_len = self.observed_tokens.len();
            if tokens.len() == prev_len {
                return;
            }
            if let Some(tail_2) = tokens.get(prev_len.saturating_sub(2)..) {
                for window in tail_2.windows(3) {
                    if let [t0, t1, next_tok] = *window {
                        self.insert_2gram(t0, t1, next_tok);
                    }
                }
            }
            if let Some(tail_3) = tokens.get(prev_len.saturating_sub(3)..) {
                for window in tail_3.windows(4) {
                    if let [t0, t1, t2, next_tok] = *window {
                        self.insert_3gram(t0, t1, t2, next_tok);
                    }
                }
            }
            if let Some(appended) = tokens.get(prev_len..) {
                self.observed_tokens.extend_from_slice(appended);
            }
            return;
        }
        for window in tokens.windows(3) {
            if let [t0, t1, next_tok] = *window {
                self.insert_2gram(t0, t1, next_tok);
            }
        }
        for window in tokens.windows(4) {
            if let [t0, t1, t2, next_tok] = *window {
                self.insert_3gram(t0, t1, t2, next_tok);
            }
        }
        self.observed_tokens.clear();
        self.observed_tokens.extend_from_slice(tokens);
    }

    /// Draft up to `max_k` continuation tokens from the trailing 3-gram / 2-gram of `history`.
    #[must_use]
    pub fn draft_continuation(&self, history: &[u32], max_k: usize) -> Vec<u32> {
        if history.len() < 2 || max_k == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(max_k);
        let mut t_minus_2 = history
            .len()
            .checked_sub(3)
            .and_then(|i| history.get(i))
            .copied();
        let (Some(&first_prev), Some(&first_cur)) = (
            history.len().checked_sub(2).and_then(|i| history.get(i)),
            history.last(),
        ) else {
            return Vec::new();
        };
        let mut t_minus_1 = first_prev;
        let mut t_cur = first_cur;

        for _ in 0..max_k {
            let next_opt = t_minus_2
                .and_then(|t0| self.lookup_3gram(t0, t_minus_1, t_cur))
                .or_else(|| self.lookup_2gram(t_minus_1, t_cur));
            let Some(next_tok) = next_opt else {
                break;
            };
            out.push(next_tok);
            t_minus_2 = Some(t_minus_1);
            t_minus_1 = t_cur;
            t_cur = next_tok;
        }
        out
    }

    /// Serialize the `64 KiB` session n-gram cache into a binary blob with magic and FNV-1a checksum (`L137.D.1`).
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(24 + self.entries.len() * 8);
        out.extend_from_slice(b"FLMDYNG1");
        out.extend_from_slice(&crate::speculative::STATIC_NGRAM_VERSION.to_le_bytes());
        let cap_u32 = match u32::try_from(self.entries.len()).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        };
        out.extend_from_slice(&cap_u32.to_le_bytes());
        let mut payload = Vec::with_capacity(self.entries.len() * 8);
        for &word in &self.entries {
            payload.extend_from_slice(&word.to_le_bytes());
        }
        let checksum = crate::speculative::cascade::fnv1a_64_bytes(&payload);
        out.extend_from_slice(&checksum.to_le_bytes());
        out.extend_from_slice(&payload);
        out
    }

    /// Deserialize a [`NgramSessionCache`] from a binary blob created by [`Self::to_bytes`] (`L137.D.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Config`] if magic, version, bucket count, or checksum is invalid.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let expected_len = 24 + NGRAM_SESSION_CACHE_BUCKETS * 8;
        if bytes.len() != expected_len {
            return Err(flm_common::Error::Config(format!(
                "NgramSessionCache binary length mismatch: expected {expected_len}, got {}",
                bytes.len()
            )));
        }
        if bytes.get(0..8) != Some(b"FLMDYNG1".as_slice()) {
            return Err(flm_common::Error::Config(
                "NgramSessionCache magic mismatch".to_owned(),
            ));
        }
        let payload = bytes.get(24..).ok_or_else(|| {
            flm_common::Error::Config("NgramSessionCache missing payload".to_owned())
        })?;
        let crc_slice = bytes.get(16..24).ok_or_else(|| {
            flm_common::Error::Config("NgramSessionCache missing checksum".to_owned())
        })?;
        let crc_arr: [u8; 8] = crc_slice.try_into().map_err(|err| {
            flm_common::Error::Config(format!("NgramSessionCache checksum slice: {err}"))
        })?;
        let expected_crc = u64::from_le_bytes(crc_arr);
        let actual_crc = crate::speculative::cascade::fnv1a_64_bytes(payload);
        if expected_crc != actual_crc {
            return Err(flm_common::Error::Config(format!(
                "NgramSessionCache checksum mismatch: expected {expected_crc:#018x}, got {actual_crc:#018x}"
            )));
        }
        let mut entries = Vec::with_capacity(NGRAM_SESSION_CACHE_BUCKETS);
        let mut populated = 0usize;
        for &arr in payload.as_chunks::<8>().0 {
            let word = u64::from_le_bytes(arr);
            if word != u64::MAX {
                populated = populated.saturating_add(1);
            }
            entries.push(word);
        }
        Ok(Self {
            entries: entries.into_boxed_slice(),
            populated_entries: populated,
            observed_tokens: Vec::new(),
            total_insertions: 0,
        })
    }

    /// Save this [`NgramSessionCache`] to `path` (`L137.D.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Io`] if writing fails.
    pub fn save_to_file(&self, path: impl AsRef<std::path::Path>) -> Result<()> {
        std::fs::write(path, self.to_bytes()).map_err(flm_common::Error::Io)
    }

    /// Load a [`NgramSessionCache`] from `path` (`L137.D.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if reading or validation fails.
    pub fn load_from_file(path: impl AsRef<std::path::Path>) -> Result<Self> {
        let bytes = std::fs::read(path).map_err(flm_common::Error::Io)?;
        Self::from_bytes(&bytes)
    }
}

/// Cap speculative draft depth $k$ by the observed `Class S` expert `miss_mask` popcount (`L110.E.1`).
///
/// When verifying $k$ draft tokens in a single pass routes the union of their experts, the miss set
/// grows with $k$; if `miss_mask.count_ones() > max_miss_budget`, scales $k$ down proportionally.
#[must_use]
pub const fn cap_draft_depth_by_miss_mask(
    requested_k: usize,
    miss_mask: u128,
    max_miss_budget: Option<u32>,
) -> usize {
    let Some(budget) = max_miss_budget else {
        return requested_k;
    };
    let popcount = miss_mask.count_ones();
    if popcount <= budget || popcount == 0 {
        return requested_k;
    }
    if budget == 0 {
        return 0;
    }
    let scaled = (requested_k * (budget as usize)).div_euclid(popcount as usize);
    if scaled == 0 { 1 } else { scaled }
}

/// Snapshot of a single KDA layer's recurrent and short-convolution state at an anchor `seq_len`.
#[derive(Debug, Clone)]
pub struct KdaLayerAnchor {
    /// Layer index in `ModelState::layers`.
    pub layer_idx: usize,
    /// Short convolution state for $Q$.
    pub conv_q: Vec<f32>,
    /// Short convolution state for $K$.
    pub conv_k: Vec<f32>,
    /// Short convolution state for $V$.
    pub conv_v: Vec<f32>,
    /// Recurrent delta-rule state matrix $S \in \mathbb{R}^{H \times D \times D}$.
    pub ssm: Vec<f32>,
}

/// Complete recurrent state anchor at a given `seq_len` (`L110.E.1`).
#[derive(Debug, Clone)]
pub struct KdaSequenceAnchor {
    /// Sequence length (`kv_cache.seq_len()`) at which this anchor was captured.
    pub seq_len: usize,
    /// Per-layer KDA recurrent and convolution state snapshots.
    pub kda_layers: Vec<KdaLayerAnchor>,
    /// Prerouter `prev_topk` snapshot at `seq_len`.
    pub prev_topk: Vec<Option<Vec<usize>>>,
    /// Prerouter `prev_prev_topk` snapshot at `seq_len`.
    pub prev_prev_topk: Vec<Option<Vec<usize>>>,
}

/// Controller managing KDA recurrent state anchors (`kda_state.restore_anchor(accepted_seq_len)`)
/// across speculative verification batches (`L110.E.1`).
#[derive(Debug, Clone, Default)]
pub struct KdaStateAnchorController {
    anchors: HashMap<usize, KdaSequenceAnchor>,
    last_restored_seq_len: Option<usize>,
}

impl KdaStateAnchorController {
    /// Construct a new empty [`KdaStateAnchorController`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            anchors: HashMap::new(),
            last_restored_seq_len: None,
        }
    }

    /// Start a new verification round: drop every anchor from earlier rounds and capture
    /// `session` at `base_seq_len`, so at most `K + 1` anchors are alive at any time.
    pub fn begin_round(&mut self, session: &SessionState, base_seq_len: usize) {
        self.anchors.clear();
        self.capture_anchor(session, base_seq_len);
    }

    /// Capture an anchor of all `LayerState::Kda` layers in `session` at `seq_len`.
    pub fn capture_anchor(&mut self, session: &SessionState, seq_len: usize) {
        let mut kda_layers = Vec::new();
        for (layer_idx, layer_state) in session.model_state.layers.iter().enumerate() {
            if let LayerState::Kda {
                conv_q,
                conv_k,
                conv_v,
                ssm,
            } = layer_state
            {
                kda_layers.push(KdaLayerAnchor {
                    layer_idx,
                    conv_q: conv_q.buffer.clone(),
                    conv_k: conv_k.buffer.clone(),
                    conv_v: conv_v.buffer.clone(),
                    ssm: ssm.state.clone(),
                });
            }
        }
        self.anchors.insert(
            seq_len,
            KdaSequenceAnchor {
                seq_len,
                kda_layers,
                prev_topk: session.model_state.prev_topk.clone(),
                prev_prev_topk: session.model_state.prev_prev_topk.clone(),
            },
        );
    }

    /// Restore the KDA recurrent and convolution state (`kda_state.restore_anchor(accepted_seq_len)`)
    /// for `session` back to `accepted_seq_len`, discarding all anchors strictly greater than `accepted_seq_len`.
    ///
    /// # Errors
    /// Returns [`flm_common::Error::InvalidArgument`] if no anchor was captured at `accepted_seq_len`
    /// or the anchored layer is no longer a KDA layer, and propagates device sync failures.
    pub fn restore_anchor(
        &mut self,
        session: &mut SessionState,
        accepted_seq_len: usize,
    ) -> Result<()> {
        let anchor = self.anchors.get(&accepted_seq_len).ok_or_else(|| {
            flm_common::Error::InvalidArgument(format!(
                "no KDA anchor captured at seq_len {accepted_seq_len}"
            ))
        })?;
        for layer_anchor in &anchor.kda_layers {
            let Some(LayerState::Kda {
                conv_q,
                conv_k,
                conv_v,
                ssm,
            }) = session.model_state.layers.get_mut(layer_anchor.layer_idx)
            else {
                return Err(flm_common::Error::InvalidArgument(format!(
                    "KDA anchor layer {} is not a KDA layer in this session",
                    layer_anchor.layer_idx
                )));
            };
            restore_kda_conv(conv_q, &layer_anchor.conv_q)?;
            restore_kda_conv(conv_k, &layer_anchor.conv_k)?;
            restore_kda_conv(conv_v, &layer_anchor.conv_v)?;
            restore_kda_ssm(ssm, &layer_anchor.ssm)?;
        }
        session.model_state.prev_topk.clone_from(&anchor.prev_topk);
        session
            .model_state
            .prev_prev_topk
            .clone_from(&anchor.prev_prev_topk);
        self.anchors.retain(|&k, _| k <= accepted_seq_len);
        self.last_restored_seq_len = Some(accepted_seq_len);
        Ok(())
    }

    /// Return the sequence length most recently restored via [`Self::restore_anchor`].
    #[must_use]
    pub const fn last_restored_seq_len(&self) -> Option<usize> {
        self.last_restored_seq_len
    }
}

fn restore_kda_conv(dst: &mut KdaConvState, src: &[f32]) -> Result<()> {
    dst.buffer.clone_from_slice(src);
    dst.sync_to_device()
}

fn restore_kda_ssm(dst: &mut KdaRecurrentState, src: &[f32]) -> Result<()> {
    dst.state.clone_from_slice(src);
    dst.sync_to_device()
}

/// Controller providing $O(1)$ KV cache sequence length inspection (`kv_cache.seq_len()`)
/// and rollback (`kv_cache.truncate(accepted_seq_len)`) across MLA and GQA layers (`L110.E.1`).
#[derive(Debug, Clone, Default)]
pub struct SpeculativeKvCache {
    cached_seq_len: usize,
    truncation_count: usize,
}

impl SpeculativeKvCache {
    /// Construct a new [`SpeculativeKvCache`] synchronized with `session`.
    #[must_use]
    pub fn from_session(session: &SessionState) -> Self {
        let cached_seq_len = Self::inspect_session_seq_len(session);
        Self {
            cached_seq_len,
            truncation_count: 0,
        }
    }

    /// Query the active KV cache sequence length across the session's MLA/GQA layers.
    #[must_use]
    pub fn inspect_session_seq_len(session: &SessionState) -> usize {
        for layer in &session.model_state.layers {
            match layer {
                LayerState::Mla(cache) => return cache.len(),
                LayerState::Gqa(cache) => return cache.len,
                LayerState::Kda { .. } | LayerState::Mamba2(_) | LayerState::Rwkv7(_) => {}
            }
        }
        session.token_history.len()
    }

    /// Return the current verified KV cache sequence length (`prompt_len + generated_tokens`).
    #[must_use]
    pub const fn seq_len(&self) -> usize {
        self.cached_seq_len
    }

    /// Number of times [`Self::truncate`] was executed on partial draft rejection.
    #[must_use]
    pub const fn truncation_count(&self) -> usize {
        self.truncation_count
    }

    /// Synchronize `cached_seq_len` from `session`.
    pub fn refresh(&mut self, session: &SessionState) {
        self.cached_seq_len = Self::inspect_session_seq_len(session);
    }

    /// Truncate all MLA/GQA KV caches in `session` back to `accepted_seq_len` (`kv_cache.truncate(accepted_seq_len)`).
    ///
    /// Only KV storage is touched: `token_history` and `step` are owned by the caller, which
    /// rewinds them with [`rewind_session_tokens`] when it had already committed the drafts.
    pub fn truncate(&mut self, session: &mut SessionState, accepted_seq_len: usize) {
        for layer in &mut session.model_state.layers {
            match layer {
                LayerState::Mla(cache) => {
                    if cache.entries.len() > accepted_seq_len {
                        cache.entries.truncate(accepted_seq_len);
                        cache.ensure_cow_pages_synced();
                    }
                }
                LayerState::Gqa(cache) => {
                    if cache.len > accepted_seq_len {
                        let target_words = cache.words_for_tokens(accepted_seq_len);
                        cache.len = accepted_seq_len;
                        cache.k.truncate(target_words);
                        cache.v.truncate(target_words);
                    }
                }
                LayerState::Kda { .. } | LayerState::Mamba2(_) | LayerState::Rwkv7(_) => {}
            }
        }
        self.cached_seq_len = accepted_seq_len;
        self.truncation_count = self.truncation_count.saturating_add(1);
    }

    /// Capture a deep clone of all MLA KV cache entries across layers for verification.
    #[must_use]
    pub fn snapshot_mla_entries(session: &SessionState) -> Vec<Vec<MlaKvEntry>> {
        session
            .model_state
            .layers
            .iter()
            .filter_map(|l| match l {
                LayerState::Mla(c) => Some(c.entries.clone()),
                _ => None,
            })
            .collect()
    }
}

/// Rewind the last `count` committed tokens from `session.token_history` and `session.step`.
///
/// Used after a verify pass that committed drafts through `decode_step` / batched forward and
/// then rejected some of them. Pair with [`SpeculativeKvCache::truncate`] for the KV side.
///
/// # Errors
/// Returns [`flm_common::Error::InvalidArgument`] if `count` exceeds the committed history or `step`.
pub fn rewind_session_tokens(session: &mut SessionState, count: usize) -> Result<()> {
    let history_len = session.token_history.len();
    if count > history_len || count > session.step {
        return Err(flm_common::Error::InvalidArgument(format!(
            "cannot rewind {count} tokens: history {history_len}, step {}",
            session.step
        )));
    }
    session.token_history.truncate(history_len - count);
    session.step -= count;
    session.bump_history_epoch();
    Ok(())
}

/// Engine-level forward-pass and acceptance telemetry for speculative decoding (`L110.E.1`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SpeculativeEngineMetrics {
    /// Total target model forward passes executed during generation (`1` per batched verification round).
    pub total_forward_passes: usize,
    /// Total generated tokens emitted across all rounds.
    pub total_tokens_generated: usize,
    /// Total draft continuation tokens proposed across all rounds.
    pub draft_tokens_proposed: usize,
    /// Total draft continuation tokens accepted across all rounds.
    pub draft_tokens_accepted: usize,
    /// Number of rounds where partial or full draft rejection occurred (`accepted < proposed`).
    pub partial_rejection_rounds: usize,
    /// Number of rounds where `accepted_drafts == 2 && drafts_proposed == 6` occurred.
    pub two_of_six_rejection_rounds: usize,
    /// Cumulative speculative verification metrics.
    pub speculative: SpeculativeMetrics,
}

mod generate_tail;
pub use generate_tail::*;

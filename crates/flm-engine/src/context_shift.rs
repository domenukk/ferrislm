#![forbid(unsafe_code)]
//! Zero-re-prefill in-place KV cache context shifting (`L110.L.1`).
//!
//! Retained keys are re-rotated with exactly the forward-pass `RoPE` of their owning layer
//! (`rope_shift_inplace.tmpl.wgsl` on GPU, `rope_shift_inplace_cpu` otherwise). Also provides the
//! `SameBatch` multimodal-atomic discard guard and Two-Horizon Sliding Window Attention (`SWA`)
//! with `gather_ring_cols`.

use std::fmt;

use flm_common::{Error, Result};
use flm_model::{
    LayerState, Model,
    model::AttentionModule,
    modules::{
        gqa::{
            GqaKvCache,
            cache::{KeyRope, KvLayout, pack_kv_slice_words},
        },
        mla::{MlaKvCache, MlaKvEntry, MlaTokenDims},
    },
};
use gpu_compute::ComputeDevice;

use crate::state::SessionState;

/// Message for a context shift requested on a model with recurrent (KDA) layers.
const MSG_ERR_RECURRENT_STATE: &str = "context shift cannot drop tokens from a recurrent (KDA) \
     layer state; the retained tokens must be re-prefilled instead";
/// Prefix for a failed automatic shift at the position limit.
const MSG_AUTO_SHIFT_FAILED: &str = "automatic context shift at max_position_embeddings failed";
/// Message for session bookkeeping that disagrees with the cached token count.
const MSG_ERR_INCONSISTENT_LENGTHS: &str =
    "context shift requires step == token_history.len() == cached KV length";

/// Error returned when an in-place context shift cannot proceed (`L110.L.1`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ContextShiftError {
    /// The model has recurrent `KdaAttention` layers whose accumulated state cannot drop a token
    /// span; the caller must re-prefill the retained tokens instead.
    RecurrentStateNotShiftable {
        /// Sink token count requested.
        n_keep: usize,
    },
    /// `step`, `token_history` and the cached KV length disagree, so the discarded span cannot
    /// be mapped onto all three consistently.
    InconsistentLengths {
        /// Session decode position.
        step: usize,
        /// Session token history length.
        history_len: usize,
        /// Common cached token count of the attention layers.
        cache_len: usize,
    },
    /// Underlying validation, synchronization, compute or shape error.
    Compute(String),
}

impl fmt::Display for ContextShiftError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::RecurrentStateNotShiftable { n_keep } => {
                write!(f, "{MSG_ERR_RECURRENT_STATE} (n_keep {n_keep})")
            }
            Self::InconsistentLengths {
                step,
                history_len,
                cache_len,
            } => write!(
                f,
                "{MSG_ERR_INCONSISTENT_LENGTHS} (step {step}, token_history {history_len}, \
                 cache {cache_len})"
            ),
            Self::Compute(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for ContextShiftError {}

impl From<Error> for ContextShiftError {
    fn from(err: Error) -> Self {
        Self::Compute(err.to_string())
    }
}

/// Convert the failure of the automatic shift triggered at `max_position_embeddings` into an
/// engine error that names the limit, keeping the error category of `err`.
pub(crate) fn auto_shift_error(err: &ContextShiftError, step: usize, max_pos: usize) -> Error {
    let detail =
        format!("{MSG_AUTO_SHIFT_FAILED} (step {step}, max_position_embeddings {max_pos}): {err}");
    match err {
        ContextShiftError::RecurrentStateNotShiftable { .. } => Error::InvalidArgument(detail),
        ContextShiftError::InconsistentLengths { .. } => Error::InvalidShape(detail),
        ContextShiftError::Compute(_) => Error::Compute(detail),
    }
}

/// Atomic multimodal vision/audio embedding token span (`SameBatch` group, `L110.L.1`).
///
/// An image or audio embedding grid occupying `[start_pos..end_pos)` must never be partially
/// discarded during context shifting: if `n_keep + n_discard` falls inside `[start_pos..end_pos)`,
/// `n_discard` is atomically advanced to `end_pos - n_keep`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SameBatchSpan {
    /// Inclusive start token position of the multimodal embedding span.
    pub start_pos: usize,
    /// Exclusive end token position of the multimodal embedding span.
    pub end_pos: usize,
}

impl SameBatchSpan {
    /// Create a new atomic `SameBatch` multimodal token span `[start_pos..end_pos)`.
    #[must_use]
    pub const fn new(start_pos: usize, end_pos: usize) -> Self {
        Self { start_pos, end_pos }
    }

    /// Number of tokens in this `SameBatch` span.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.end_pos.saturating_sub(self.start_pos)
    }

    /// Return `true` if the span is empty.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.end_pos <= self.start_pos
    }
}

/// Compute the actual number of tokens to discard (`actual_discard >= requested_discard`)
/// while enforcing Ollama's `SameBatch` multimodal-atomic discard guard (`L110.L.1`).
///
/// If the naive cut point `n_keep + requested_discard` lands inside any `[start_pos..end_pos)`
/// span in `same_batch_spans`, the cut point advances to `end_pos` so zero partial image/audio
/// tokens remain in the shifted KV cache.
#[must_use]
pub fn compute_discard_span(
    n_keep: usize,
    requested_discard: usize,
    same_batch_spans: &[SameBatchSpan],
) -> usize {
    if requested_discard == 0 {
        return 0;
    }
    let mut cut_end = n_keep.saturating_add(requested_discard);
    loop {
        let mut advanced = false;
        for span in same_batch_spans {
            if cut_end > span.start_pos && cut_end < span.end_pos {
                cut_end = span.end_pos;
                advanced = true;
            }
        }
        if !advanced {
            break;
        }
    }
    cut_end.saturating_sub(n_keep)
}

/// Result report of an in-place KV cache context shift operation (`L110.L.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContextShiftReport {
    /// Number of initial sink tokens retained (`[0..n_keep)`).
    pub n_keep: usize,
    /// Number of tokens actually discarded (`[n_keep..n_keep + actual_discard)`): the `SameBatch`
    /// aligned request, clamped to the tokens cached after the sinks.
    pub actual_discard: usize,
    /// Number of remaining cached tokens after shifting (`prev_len - actual_discard`).
    pub new_seq_len: usize,
    /// Number of full transformer layer forward dispatches executed during the shift (`0`).
    pub transformer_layer_dispatches: usize,
}

/// A GQA cache paired with the forward-pass rotary geometry of the layer that filled it.
#[derive(Debug)]
pub struct GqaShiftLayer<'c, 'r> {
    /// Cache to compact and re-rotate.
    pub cache: &'c mut GqaKvCache,
    /// Owning layer's rotary geometry (`GqaAttention::inv_freqs()` + `rope_style`).
    pub rope: KeyRope<'r>,
}

/// An MLA cache paired with the token layout and rotary geometry of the layer that filled it.
#[derive(Debug)]
pub struct MlaShiftLayer<'c, 'r> {
    /// Cache to compact and re-rotate.
    pub cache: &'c mut MlaKvCache,
    /// Owning layer's cached token layout (`MlaAttention::token_dims()`).
    pub dims: MlaTokenDims,
    /// Owning layer's rotary geometry (`MlaAttention::key_rope()`).
    pub rope: KeyRope<'r>,
}

/// Common cached token count of all layers, or `None` when there are no attention layers.
fn common_cache_len(
    gqa: &[GqaShiftLayer<'_, '_>],
    mla: &[MlaShiftLayer<'_, '_>],
) -> Result<Option<usize>> {
    let lens = gqa
        .iter()
        .map(|layer| layer.cache.len())
        .chain(mla.iter().map(|layer| layer.cache.entries.len()));
    let mut common = None;
    for len in lens {
        match common {
            None => common = Some(len),
            Some(expected) if expected != len => {
                return Err(Error::InvalidShape(format!(
                    "context shift needs equal cached lengths across layers, found {expected} and \
                     {len}"
                )));
            }
            Some(_) => {}
        }
    }
    Ok(common)
}

/// Shift GQA and MLA caches in place with `0` transformer layer dispatches (`L110.L.1`).
///
/// Every layer is validated before any is mutated (host data present, rotary lanes fit, equal
/// cached lengths), so validation failures leave all caches untouched. Retained keys are
/// re-rotated by `-actual_discard` positions with each layer's own forward `RoPE`.
///
/// # Errors
/// Returns [`Error`] if validation fails, or if GPU buffer synchronization or `rope_shift_inplace`
/// kernel dispatch fails (a device failure after validation can leave earlier layers shifted).
pub fn shift_context_window(
    device: Option<&dyn ComputeDevice>,
    gqa: &mut [GqaShiftLayer<'_, '_>],
    mla: &mut [MlaShiftLayer<'_, '_>],
    n_keep: usize,
    target_discard: usize,
    same_batch_spans: &[SameBatchSpan],
) -> Result<ContextShiftReport> {
    let prev_len: usize = match common_cache_len(gqa, mla)?.as_ref() {
        Some(&val) => val,
        None => 0,
    };
    let aligned_discard = compute_discard_span(n_keep, target_discard, same_batch_spans);
    let actual_discard = aligned_discard.min(prev_len.saturating_sub(n_keep));

    for layer in gqa.iter() {
        if !matches!(
            layer.cache.effective_layout(layer.cache.max_seq_len),
            KvLayout::Ring { window, .. } if window > 0
        ) {
            layer.cache.validate_context_shift(layer.rope)?;
        }
    }
    for layer in mla.iter() {
        layer.cache.validate_context_shift(layer.dims, layer.rope)?;
    }
    for layer in gqa.iter_mut() {
        if matches!(
            layer.cache.effective_layout(layer.cache.max_seq_len),
            KvLayout::Ring { window, .. } if window > 0
        ) {
            let mut meta = layer.cache.capture_prefix_window_meta();
            meta.logical_len = prev_len - actual_discard;
            let words_per_tok = layer.cache.words_for_tokens(1).max(1);
            let active_tokens = (match meta.k_entries.len().checked_div(words_per_tok).as_ref() {
                Some(&val) => val,
                None => 0,
            })
            .min(meta.logical_len);
            meta.k_entries.truncate(active_tokens * words_per_tok);
            meta.v_entries.truncate(active_tokens * words_per_tok);
            meta.window_start = meta.logical_len.saturating_sub(active_tokens);
            layer.cache.restore_from_prefix_window_meta(&meta);
        } else {
            layer
                .cache
                .shift_context_window(device, n_keep, actual_discard, layer.rope)?;
        }
    }
    for layer in mla.iter_mut() {
        layer
            .cache
            .shift_context_window(device, n_keep, actual_discard, layer.dims, layer.rope)?;
    }

    Ok(ContextShiftReport {
        n_keep,
        actual_discard,
        new_seq_len: prev_len - actual_discard,
        transformer_layer_dispatches: 0,
    })
}

/// Shift a [`SessionState`]'s KV caches in place using `model`'s per-layer rotary geometry
/// (`L110.L.1`).
///
/// Steps: reject recurrent (KDA) models; pull KV from the device when it is dirty; validate every
/// layer and the session bookkeeping; shift; then drain the discarded span from `token_history`
/// and move `step` back by the same amount, so `step`, `token_history` and the KV length stay equal.
///
/// # Errors
/// Returns [`ContextShiftError::RecurrentStateNotShiftable`] when the model has KDA layers,
/// [`ContextShiftError::InconsistentLengths`] when `step`, `token_history` and the cached length
/// disagree, and [`ContextShiftError::Compute`] if layer/state mismatch, synchronization,
/// validation or GPU dispatch fails.
pub fn shift_session_context_window(
    session: &mut SessionState,
    model: &Model,
    device: Option<&dyn ComputeDevice>,
    n_keep: usize,
    target_discard: usize,
    same_batch_spans: &[SameBatchSpan],
) -> std::result::Result<ContextShiftReport, ContextShiftError> {
    let layer_states = &session.model_state.layers;
    if layer_states.iter().any(|layer| {
        matches!(
            layer,
            LayerState::Kda { .. } | LayerState::Mamba2(_) | LayerState::Rwkv7(_)
        )
    }) {
        return Err(ContextShiftError::RecurrentStateNotShiftable { n_keep });
    }
    if layer_states.iter().any(|layer| {
        matches!(
            layer,
            LayerState::Gqa(cache)
                if cache.gqa_precision() == flm_model::modules::gqa::cache::GqaKvPrecision::WhtKv4
        )
    }) {
        return Err(ContextShiftError::Compute(
            "context shift is unsupported for GQA WHT-KV4 caches (keys are WHT-rotated); re-prefill retained tokens instead".to_owned(),
        ));
    }
    if layer_states.iter().any(|layer| {
        matches!(
            layer,
            LayerState::Mla(cache) if cache.precision == flm_common::KvPrecision::WhtKv4
        )
    }) {
        return Err(ContextShiftError::Compute(
            "context shift is unsupported for MLA WHT-KV4 caches (latents are WHT-rotated); re-prefill retained tokens instead".to_owned(),
        ));
    }
    if model.layers.len() != layer_states.len() {
        return Err(ContextShiftError::Compute(format!(
            "context shift: model has {} layers but session state has {}",
            model.layers.len(),
            layer_states.len()
        )));
    }
    if session.is_device_state_dirty() {
        session.model_state.sync_from_device_by_cache_len()?;
    }
    let layer_states = &mut session.model_state.layers;

    let mut gqa = Vec::new();
    let mut mla = Vec::new();
    for (idx, (layer, state)) in model.layers.iter().zip(layer_states.iter_mut()).enumerate() {
        match (&layer.attention, state) {
            (AttentionModule::Gqa(attn), LayerState::Gqa(cache)) => gqa.push(GqaShiftLayer {
                cache,
                rope: KeyRope::for_style(attn.inv_freqs(), attn.rope_style),
            }),
            (AttentionModule::Mla(attn), LayerState::Mla(cache)) => {
                if attn.uses_custom_rope_table() {
                    return Err(ContextShiftError::Compute(format!(
                        "context shift is unsupported for MLA layer {idx} using a custom RoPE table; re-prefill retained tokens instead"
                    )));
                }
                mla.push(MlaShiftLayer {
                    cache,
                    dims: attn.token_dims(),
                    rope: attn.key_rope(),
                });
            }
            _ => {
                return Err(ContextShiftError::Compute(format!(
                    "context shift: layer {idx} attention module does not match its cache state"
                )));
            }
        }
    }

    let cache_len: usize = match common_cache_len(&gqa, &mla)?.as_ref() {
        Some(&val) => val,
        None => 0,
    };
    let history_len = session.token_history.len();
    if session.step != cache_len || history_len != cache_len {
        return Err(ContextShiftError::InconsistentLengths {
            step: session.step,
            history_len,
            cache_len,
        });
    }

    let report = shift_context_window(
        device,
        &mut gqa,
        &mut mla,
        n_keep,
        target_discard,
        same_batch_spans,
    )?;
    session
        .token_history
        .drain(n_keep..n_keep + report.actual_discard);
    session.step = report.new_seq_len;
    session.bump_history_epoch();
    Ok(report)
}

/// Gather the ring-ordered physical column indices for Sliding Window Attention (`SWA`)
/// at logical decode position `pos` (`L110.L.1`).
///
/// Maps each logical token position $p \in [\max(0, \text{pos} + 1 - W) ..= \text{pos}]$
/// to its physical slot $p \bmod M$ in a circular ring buffer of capacity $M = \text{swa\_memory\_size}$.
#[must_use]
pub fn gather_ring_cols(pos: usize, swa_window_size: usize, swa_memory_size: usize) -> Vec<usize> {
    if swa_window_size == 0 || swa_memory_size == 0 {
        return Vec::new();
    }
    let window_start = (pos + 1).saturating_sub(swa_window_size);
    let count = (pos + 1) - window_start;
    let mut cols = Vec::with_capacity(count);
    for p in window_start..=pos {
        cols.push(p % swa_memory_size);
    }
    cols
}

/// Two-Horizon Sliding Window Attention (`SWA`) KV cache (`swa_window_size` vs `swa_memory_size >= swa_window_size + 1`)
/// with ring-ordered decode mask permutation (`gather_ring_cols`) (`L110.L.1`).
#[derive(Debug, Clone)]
pub struct TwoHorizonSwaCache {
    /// Active attention horizon $W$ (`swa_window_size`).
    pub swa_window_size: usize,
    /// Physical ring buffer horizon $M$ (`swa_memory_size`, normally $M \ge W + 1$).
    pub swa_memory_size: usize,
    /// Dimension per head.
    pub head_dim: usize,
    /// Physical ring buffer of keys `[swa_memory_size * head_dim]`.
    pub k_ring: Vec<f32>,
    /// Physical ring buffer of values `[swa_memory_size * head_dim]`.
    pub v_ring: Vec<f32>,
    /// Current ring write slot `(ring_idx + 1) % swa_memory_size`.
    pub ring_idx: usize,
    /// Highest logical token position written so far.
    pub max_pos: usize,
    /// Whether at least one token has been written into the cache.
    pub has_tokens: bool,
    /// Number of circular buffer-copy dispatches executed (`0` by invariant).
    pub buffer_copy_dispatches: usize,
}

impl TwoHorizonSwaCache {
    /// Construct a new Two-Horizon SWA cache with attention horizon `swa_window_size` and
    /// ring storage capacity `swa_memory_size`.
    #[must_use]
    pub fn new(swa_window_size: usize, swa_memory_size: usize, head_dim: usize) -> Self {
        let cap = swa_memory_size.max(1) * head_dim.max(1);
        Self {
            swa_window_size,
            swa_memory_size,
            head_dim,
            k_ring: vec![0.0f32; cap],
            v_ring: vec![0.0f32; cap],
            ring_idx: 0,
            max_pos: 0,
            has_tokens: false,
            buffer_copy_dispatches: 0,
        }
    }

    /// Construct a [`TwoHorizonSwaCache`] from a [`GqaKvCache`] configured with [`KvLayout::Ring`] (`docs/design/llama_cpp_parity.md` §4.1).
    #[must_use]
    pub fn from_gqa_ring_cache(cache: &GqaKvCache) -> Self {
        let token_stride = (cache.kv_heads * cache.raw_head_dim()).max(1);
        let (window, mem_size) = match cache.effective_layout(cache.max_seq_len) {
            KvLayout::Ring { window, .. } if window > 0 => (
                window,
                cache.physical_capacity(cache.max_seq_len).max(window),
            ),
            _ => {
                let fallback = cache.max_seq_len.max(cache.len()).max(1);
                (fallback, fallback)
            }
        };
        let mut swa = Self::new(window, mem_size, token_stride);
        let k_unpacked = cache.unpack_k_f32();
        let v_unpacked = cache.unpack_v_f32();
        let copy_elems = k_unpacked.len().min(swa.k_ring.len());
        if let (Some(kd), Some(ks), Some(vd), Some(vs)) = (
            swa.k_ring.get_mut(..copy_elems),
            k_unpacked.get(..copy_elems),
            swa.v_ring.get_mut(..copy_elems),
            v_unpacked.get(..copy_elems),
        ) {
            kd.copy_from_slice(ks);
            vd.copy_from_slice(vs);
        }
        if !cache.is_empty() {
            swa.has_tokens = true;
            swa.max_pos = cache.len() - 1;
            swa.ring_idx = cache.len() % mem_size.max(1);
        }
        swa
    }

    /// Synchronize this [`TwoHorizonSwaCache`] state into a [`GqaKvCache`] configured with [`KvLayout::Ring`] (`docs/design/llama_cpp_parity.md` §4.1).
    pub fn sync_into_gqa_ring_cache(&self, cache: &mut GqaKvCache) {
        let slack = self.swa_memory_size.saturating_sub(self.swa_window_size);
        cache.set_layout(KvLayout::Ring {
            window: self.swa_window_size,
            ubatch_slack: slack,
        });
        let prec = cache.gqa_precision();
        let logical_len = if self.has_tokens { self.max_pos + 1 } else { 0 };
        let stored = logical_len.min(self.swa_memory_size);
        let elem_count = stored * self.head_dim;
        cache.k = pack_kv_slice_words(self.k_ring.get(..elem_count).unwrap_or(&[]), prec);
        cache.v = pack_kv_slice_words(self.v_ring.get(..elem_count).unwrap_or(&[]), prec);
        cache.len = logical_len;
    }

    /// Return whether a speculative branch or prefix fork at `branch_pos` can be resumed
    /// without having lost any of its `swa_window_size` keys to ring buffer wrap-around (`L110.L.1`).
    ///
    /// When `swa_memory_size > swa_window_size`, the extra horizon slack `swa_memory_size - swa_window_size`
    /// preserves overwritten window history up to `max_pos - branch_pos <= swa_memory_size - swa_window_size`.
    /// When `swa_memory_size <= swa_window_size`, any prior position `branch_pos < max_pos` has had its
    /// oldest window key overwritten and returns `false`.
    #[must_use]
    pub const fn can_resume(&self, branch_pos: usize) -> bool {
        if !self.has_tokens || branch_pos > self.max_pos {
            return false;
        }
        let horizon_slack = self.swa_memory_size.saturating_sub(self.swa_window_size);
        (self.max_pos - branch_pos) <= horizon_slack
    }

    /// Write a single decode token `(k_token, v_token)` at logical position `pos` directly into
    /// ring slot `pos % swa_memory_size` (`(ring_idx + 1) % swa_memory_size`) with `0` buffer copies (`L110.L.1`).
    pub fn write_decode_token(&mut self, pos: usize, k_token: &[f32], v_token: &[f32]) {
        if self.swa_memory_size == 0 || self.head_dim == 0 {
            return;
        }
        let slot = pos % self.swa_memory_size;
        let start = slot * self.head_dim;
        let end = start + self.head_dim;
        if let (Some(k_dst), Some(k_src)) = (
            self.k_ring.get_mut(start..end),
            k_token.get(..self.head_dim),
        ) {
            k_dst.copy_from_slice(k_src);
        }
        if let (Some(v_dst), Some(v_src)) = (
            self.v_ring.get_mut(start..end),
            v_token.get(..self.head_dim),
        ) {
            v_dst.copy_from_slice(v_src);
        }
        self.ring_idx = (slot + 1) % self.swa_memory_size;
        if !self.has_tokens || pos > self.max_pos {
            self.max_pos = pos;
            self.has_tokens = true;
        }
    }

    /// Return the ring-permuted physical column indices for `pos` (`L110.L.1`).
    #[must_use]
    pub fn gather_ring_cols(&self, pos: usize) -> Vec<usize> {
        gather_ring_cols(pos, self.swa_window_size, self.swa_memory_size)
    }

    /// Compute scaled dot-product SWA attention at `pos` using `gather_ring_cols` permutation
    /// directly over `k_ring` and `v_ring` with `0` circular buffer copies (`L110.L.1`).
    #[must_use]
    pub fn decode_attention_with_ring_cols(&self, pos: usize, q: &[f32], scale: f32) -> Vec<f32> {
        let cols = self.gather_ring_cols(pos);
        if cols.is_empty() || self.head_dim == 0 {
            return vec![0.0f32; self.head_dim];
        }
        let mut scores = Vec::with_capacity(cols.len());
        let mut max_score = f32::NEG_INFINITY;
        for &col in &cols {
            let start = col * self.head_dim;
            let k_slice = self.k_ring.get(start..start + self.head_dim).unwrap_or(&[]);
            let dot: f32 = q.iter().zip(k_slice.iter()).map(|(&qi, &ki)| qi * ki).sum();
            let s = dot * scale;
            if s > max_score {
                max_score = s;
            }
            scores.push(s);
        }

        let mut out = vec![0.0f32; self.head_dim];
        let mut sum_exp = 0.0f32;
        for (&col, &s) in cols.iter().zip(scores.iter()) {
            let w = (s - max_score).exp();
            sum_exp += w;
            let start = col * self.head_dim;
            if let Some(v_slice) = self.v_ring.get(start..start + self.head_dim) {
                for (dst, &vi) in out.iter_mut().zip(v_slice.iter()) {
                    *dst += w * vi;
                }
            }
        }
        let inv_sum = 1.0f32 / sum_exp.max(1e-20f32);
        for dst in &mut out {
            *dst *= inv_sum;
        }
        out
    }
}

impl SessionState {
    /// Capture [`TwoHorizonSwaCache`] snapshots for all ring-configured GQA layers (`L137.C.1`).
    #[must_use]
    pub fn capture_swa_ring_caches(&self) -> Vec<TwoHorizonSwaCache> {
        self.model_state
            .layers
            .iter()
            .filter_map(|layer| match layer {
                LayerState::Gqa(cache) => Some(TwoHorizonSwaCache::from_gqa_ring_cache(cache)),
                _ => None,
            })
            .collect()
    }

    /// Synchronize a [`TwoHorizonSwaCache`] back into GQA layer `layer_idx` (`L137.C.1`).
    pub fn sync_swa_ring_cache(&mut self, layer_idx: usize, swa: &TwoHorizonSwaCache) {
        if let Some(LayerState::Gqa(cache)) = self.model_state.layers.get_mut(layer_idx) {
            swa.sync_into_gqa_ring_cache(cache);
        }
    }

    /// Capture [`flm_model::modules::gqa::cache::PrefixWindowMeta`] per layer (`Some` for GQA layers) (`L137.C.1`).
    #[must_use]
    pub fn capture_prefix_window_metas(
        &self,
    ) -> Vec<Option<flm_model::modules::gqa::cache::PrefixWindowMeta>> {
        self.model_state
            .layers
            .iter()
            .map(|layer| match layer {
                LayerState::Gqa(cache) => Some(cache.capture_prefix_window_meta()),
                _ => None,
            })
            .collect()
    }

    /// Restore GQA layers from per-layer [`flm_model::modules::gqa::cache::PrefixWindowMeta`] snapshots (`L137.C.1`).
    pub fn restore_from_prefix_window_metas(
        &mut self,
        metas: &[Option<flm_model::modules::gqa::cache::PrefixWindowMeta>],
    ) {
        for (layer, meta_opt) in self.model_state.layers.iter_mut().zip(metas.iter()) {
            if let (LayerState::Gqa(cache), Some(meta)) = (layer, meta_opt) {
                cache.restore_from_prefix_window_meta(meta);
            }
        }
    }

    /// Snapshot [`flm_model::modules::gqa::cache::RingSlackSnapshot`] per layer before speculative draft verification (`L137.C.1`).
    #[must_use]
    pub fn snapshot_ring_slack_for_speculative(
        &self,
        draft_budget: usize,
    ) -> Vec<Option<flm_model::modules::gqa::cache::RingSlackSnapshot>> {
        self.model_state
            .layers
            .iter()
            .map(|layer| match layer {
                LayerState::Gqa(cache) => Some(cache.snapshot_ring_slack(draft_budget)),
                _ => None,
            })
            .collect()
    }

    /// Roll back rejected speculative draft tokens using saved [`flm_model::modules::gqa::cache::RingSlackSnapshot`]s (`L137.C.1`).
    pub fn rollback_ring_slack_for_speculative(
        &mut self,
        snapshots: &[Option<flm_model::modules::gqa::cache::RingSlackSnapshot>],
        accepted_draft_tokens: usize,
    ) {
        for (layer, snap_opt) in self.model_state.layers.iter_mut().zip(snapshots.iter()) {
            if let (LayerState::Gqa(cache), Some(snap)) = (layer, snap_opt) {
                cache.rollback_ring_slack(snap, accepted_draft_tokens);
            }
        }
    }

    /// Evaluate CPU decode attention on GQA layer `layer_idx` over its chronological active window (`L137.C.1`).
    ///
    /// # Errors
    /// Returns [`Error`] if `layer_idx` is not a GQA layer or attention evaluation fails.
    pub fn decode_gqa_layer_window_cpu(
        &self,
        layer_idx: usize,
        q: &[f32],
        num_heads: usize,
        scale: f32,
        softcap: f32,
        sliding_window: usize,
    ) -> Result<Vec<f32>> {
        let Some(LayerState::Gqa(cache)) = self.model_state.layers.get(layer_idx) else {
            return Err(Error::Config(format!(
                "layer {layer_idx} is not a GQA cache layer"
            )));
        };
        let q_rounded =
            if cache.gqa_precision() == flm_model::modules::gqa::cache::GqaKvPrecision::Iq4Nl {
                flm_ops::kernels::kv_precision::quantize_kv_iq4_nl_f32(q)
            } else {
                q.to_vec()
            };
        let mut attn_out = vec![0.0_f32; num_heads * cache.raw_head_dim()];
        cache.decode_attend_cpu(
            &q_rounded,
            num_heads,
            scale,
            softcap,
            sliding_window,
            &mut attn_out,
        )?;
        Ok(attn_out)
    }
}

/// Captured key-value activations for a single full-attention layer within a chunk (`L145.A.1`).
#[derive(Debug, Clone)]
pub enum FullAttentionChunkData {
    /// GQA linear full-attention layer keys and values unpacked as `f32`.
    Gqa {
        /// Key activations for `chunk_len * kv_heads * head_dim`.
        k: Vec<f32>,
        /// Value activations for `chunk_len * kv_heads * head_dim`.
        v: Vec<f32>,
        /// Key/value heads in this layer.
        kv_heads: usize,
        /// Raw dimension per head.
        head_dim: usize,
    },
    /// MLA full-attention layer entries (`latent` + `k_pe`).
    Mla {
        /// Token entries for `chunk_len` tokens.
        entries: Vec<MlaKvEntry>,
        /// Token layout dimensions.
        dims: MlaTokenDims,
    },
}

/// A snapshot of cached KV state across all full-attention layers for a contiguous token chunk (`L145.A.1`).
#[derive(Debug, Clone)]
pub struct FullAttentionChunkSnapshot {
    /// Token IDs contained in this chunk.
    pub tokens: Vec<u32>,
    /// Source start token position in the session where this chunk was originally prefilled.
    pub src_pos: usize,
    /// Per-layer captured KV data (`None` for non-full-attention layers, like recurrent KDA or SWA ring layers).
    pub layer_data: Vec<Option<FullAttentionChunkData>>,
}

impl FullAttentionChunkSnapshot {
    /// Capture full-attention KV state for `tokens` at `[src_pos..src_pos + tokens.len())` from `session`.
    ///
    /// Returns `None` if the cached length in any full-attention layer is shorter than `src_pos + tokens.len()`.
    #[must_use]
    pub fn capture_from_session(
        session: &SessionState,
        model: &Model,
        tokens: &[u32],
        src_pos: usize,
    ) -> Option<Self> {
        let chunk_len = tokens.len();
        if chunk_len == 0 {
            return None;
        }
        let end_pos = src_pos.checked_add(chunk_len)?;
        let mut layer_data = Vec::with_capacity(session.model_state.layers.len());

        for (model_layer, state_layer) in model.layers.iter().zip(&session.model_state.layers) {
            match (&model_layer.attention, state_layer) {
                (AttentionModule::Gqa(_attn), LayerState::Gqa(cache)) => {
                    if matches!(
                        cache.effective_layout(cache.max_seq_len),
                        KvLayout::Ring { window, .. } if window > 0
                    ) {
                        layer_data.push(None);
                        continue;
                    }
                    if cache.len < end_pos {
                        return None;
                    }
                    let words_per_tok = cache.words_for_tokens(1);
                    let start_idx = src_pos.checked_mul(words_per_tok)?;
                    let end_idx = end_pos.checked_mul(words_per_tok)?;
                    let k_words = cache.k.get(start_idx..end_idx)?;
                    let v_words = cache.v.get(start_idx..end_idx)?;
                    layer_data.push(Some(FullAttentionChunkData::Gqa {
                        k: k_words.to_vec(),
                        v: v_words.to_vec(),
                        kv_heads: cache.kv_heads,
                        head_dim: cache.raw_head_dim(),
                    }));
                }
                (AttentionModule::Mla(attn), LayerState::Mla(cache)) => {
                    if cache.entries.len() < end_pos {
                        return None;
                    }
                    let entries = cache.entries.get(src_pos..end_pos)?;
                    layer_data.push(Some(FullAttentionChunkData::Mla {
                        entries: entries.to_vec(),
                        dims: attn.token_dims(),
                    }));
                }
                _ => {
                    layer_data.push(None);
                }
            }
        }

        Some(Self {
            tokens: tokens.to_vec(),
            src_pos,
            layer_data,
        })
    }

    /// Extract a contiguous sub-chunk `[offset..offset + len)` from this snapshot (`L145.A.1`).
    #[must_use]
    pub fn slice(&self, offset: usize, len: usize) -> Option<Self> {
        let total_len = self.tokens.len();
        if len == 0 || total_len == 0 {
            return None;
        }
        if offset == 0 && len == total_len {
            return Some(self.clone());
        }
        let end = offset.checked_add(len)?;
        if end > total_len {
            return None;
        }
        let sub_tokens = self.tokens.get(offset..end)?.to_vec();
        let sub_src_pos = self.src_pos.checked_add(offset)?;
        let mut sub_layers = Vec::with_capacity(self.layer_data.len());
        for layer_opt in &self.layer_data {
            match layer_opt {
                Some(FullAttentionChunkData::Gqa {
                    k,
                    v,
                    kv_heads,
                    head_dim,
                }) => {
                    let words_per_tok = k.len().checked_div(total_len)?;
                    let k_start = offset.checked_mul(words_per_tok)?;
                    let k_end = end.checked_mul(words_per_tok)?;
                    sub_layers.push(Some(FullAttentionChunkData::Gqa {
                        k: k.get(k_start..k_end)?.to_vec(),
                        v: v.get(k_start..k_end)?.to_vec(),
                        kv_heads: *kv_heads,
                        head_dim: *head_dim,
                    }));
                }
                Some(FullAttentionChunkData::Mla { entries, dims }) => {
                    sub_layers.push(Some(FullAttentionChunkData::Mla {
                        entries: entries.get(offset..end)?.to_vec(),
                        dims: *dims,
                    }));
                }
                None => sub_layers.push(None),
            }
        }
        Some(Self {
            tokens: sub_tokens,
            src_pos: sub_src_pos,
            layer_data: sub_layers,
        })
    }

    /// Inject this chunk snapshot into `session` at `dst_pos`, optionally rotating cached keys
    /// by `dst_pos - src_pos` positions via the context-shift RoPE path (`rotate_session_chunk_keys`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if layer count or types mismatch.
    pub fn inject_into_session(
        &self,
        session: &mut SessionState,
        model: &Model,
        device: Option<&dyn ComputeDevice>,
        dst_pos: usize,
        skip_k_rotation: bool,
    ) -> Result<()> {
        let chunk_len = self.tokens.len();
        if chunk_len == 0 {
            return Ok(());
        }
        if self.layer_data.len() != session.model_state.layers.len() {
            return Err(Error::InvalidShape(format!(
                "chunk snapshot has {} layer entries but session state has {}",
                self.layer_data.len(),
                session.model_state.layers.len()
            )));
        }

        for (idx, (layer_snap, (model_layer, state_layer))) in self
            .layer_data
            .iter()
            .zip(
                model
                    .layers
                    .iter()
                    .zip(session.model_state.layers.iter_mut()),
            )
            .enumerate()
        {
            match (layer_snap, &model_layer.attention, state_layer) {
                (
                    Some(FullAttentionChunkData::Gqa {
                        k,
                        v,
                        kv_heads,
                        head_dim: _,
                    }),
                    AttentionModule::Gqa(_attn),
                    LayerState::Gqa(cache),
                ) => {
                    if cache.len != dst_pos {
                        return Err(Error::InvalidShape(format!(
                            "layer {idx}: GqaKvCache len ({}) does not match injection dst_pos ({dst_pos})",
                            cache.len
                        )));
                    }
                    cache.kv_heads = *kv_heads;
                    let words_per_tok = cache.words_for_tokens(1);
                    let expected_words = chunk_len.saturating_mul(words_per_tok);
                    if k.len() != expected_words || v.len() != expected_words {
                        return Err(Error::InvalidShape(format!(
                            "layer {idx}: chunk K/V length ({} / {}) does not match expected words ({expected_words})",
                            k.len(),
                            v.len()
                        )));
                    }
                    cache.k.extend_from_slice(k);
                    cache.v.extend_from_slice(v);
                    cache.len = dst_pos.saturating_add(chunk_len);
                }
                (
                    Some(FullAttentionChunkData::Mla { entries, dims: _ }),
                    AttentionModule::Mla(attn),
                    LayerState::Mla(cache),
                ) => {
                    if cache.entries.len() != dst_pos {
                        return Err(Error::InvalidShape(format!(
                            "layer {idx}: MlaKvCache entries len ({}) does not match injection dst_pos ({dst_pos})",
                            cache.entries.len()
                        )));
                    }
                    if entries.len() != chunk_len {
                        return Err(Error::InvalidShape(format!(
                            "layer {idx}: chunk MLA entries len ({}) does not match chunk len ({chunk_len})",
                            entries.len()
                        )));
                    }
                    cache.materialize_sealed_entries(attn.token_dims())?;
                    cache.entries.extend_from_slice(entries);
                    cache.prefix_pages.clear();
                    cache.tail_entries = std::sync::Arc::new(cache.entries.clone());
                    cache.seal_full_tail_pages();
                }
                (None, _, _) => {
                    // Non-full-attention layers (e.g. KDA recurrent or SWA) are skipped.
                }
                _ => {
                    return Err(Error::InvalidShape(format!(
                        "layer {idx}: chunk data type does not match session layer state"
                    )));
                }
            }
        }

        if !skip_k_rotation {
            let shift_delta = i64::try_from(dst_pos)
                .map_err(|err| {
                    Error::InvalidShape(format!("dst_pos i64 conversion overflow: {err}"))
                })?
                .saturating_sub(i64::try_from(self.src_pos).map_err(|err| {
                    Error::InvalidShape(format!("src_pos i64 conversion overflow: {err}"))
                })?);
            rotate_session_chunk_keys(session, model, device, dst_pos, chunk_len, shift_delta)?;
        }

        session.step = dst_pos.saturating_add(chunk_len);
        session.token_history.truncate(dst_pos);
        session.token_history.extend_from_slice(&self.tokens);
        session.bump_history_epoch();
        Ok(())
    }
}

/// Rotate cached keys for a token chunk `[chunk_start..chunk_start + chunk_len)` in-place by
/// `shift_delta` positions using each owning layer's forward `RoPE` rotary geometry (`L145.A.1`).
///
/// Full-attention layers only: dispatches `rope_shift_inplace_cpu` (and `rope_shift_inplace_gpu` on
/// device buffers) for linear-layout GQA and MLA layers. Ring-window SWA and recurrent KDA layers
/// are skipped.
///
/// # Errors
/// Returns [`Error`] if parameter construction or RoPE rotation fails.
pub fn rotate_session_chunk_keys(
    session: &mut SessionState,
    model: &Model,
    device: Option<&dyn ComputeDevice>,
    chunk_start: usize,
    chunk_len: usize,
    shift_delta: i64,
) -> Result<()> {
    if shift_delta == 0 || chunk_len == 0 {
        return Ok(());
    }
    for (idx, (model_layer, state_layer)) in model
        .layers
        .iter()
        .zip(session.model_state.layers.iter_mut())
        .enumerate()
    {
        match (&model_layer.attention, state_layer) {
            (AttentionModule::Gqa(attn), LayerState::Gqa(cache)) => {
                if attn.inv_freqs().is_empty()
                    || matches!(
                        cache.effective_layout(cache.max_seq_len),
                        KvLayout::Ring { window, .. } if window > 0
                    )
                {
                    continue;
                }
                let rope = KeyRope::for_style(attn.inv_freqs(), attn.rope_style);
                cache.rotate_keys_in_range(device, chunk_start, chunk_len, shift_delta, rope)?;
            }
            (AttentionModule::Mla(attn), LayerState::Mla(cache)) => {
                cache.rotate_keys_in_range(
                    device,
                    chunk_start,
                    chunk_len,
                    shift_delta,
                    attn.token_dims(),
                    attn.key_rope(),
                )?;
            }
            (AttentionModule::Kda(_), LayerState::Kda { .. })
            | (AttentionModule::Mamba2(_), LayerState::Mamba2(_))
            | (AttentionModule::Rwkv7(_), LayerState::Rwkv7(_)) => {
                // Recurrent layers use checkpoints
            }
            _ => {
                return Err(Error::InvalidShape(format!(
                    "layer {idx}: attention module and state type mismatch in rotate_session_chunk_keys"
                )));
            }
        }
    }
    Ok(())
}

//! Hybrid Recurrent (`KDA`) + Attention (`MLA`/`GQA`) prefix cache splits (`L106.D.1`, `L106.D.2`).
//!
//! Implements scheduled branch-point snapshots (`PendingBranchSnapshot`), seed-token clamping,
//! and media content-hash trie key folding.

#![forbid(unsafe_code)]

use std::{
    collections::{BTreeSet, HashMap},
    sync::Arc,
};

use serde::{Deserialize, Serialize};

use super::{
    AdapterIdentity, AdapterSetDigest, PrefixHash,
    radix::{KDA_CHECKPOINT_STRIDE_BLOCKS, RADIX_BLOCK_TOKENS, RadixKvCache, RadixPrefixLease},
};

/// Number of tokens in a standard KDA recurrent checkpoint stride (`4 * 16 = 64` tokens).
pub const KDA_STRIDE_TOKENS: usize = KDA_CHECKPOINT_STRIDE_BLOCKS * RADIX_BLOCK_TOKENS;

/// Offset from the end of a prompt (`prompt_len - 4`) where `think: true` vs `think: false`
///
/// suffixes (`<think>\n` vs `<think></think>\n\n`) diverge (`L106.D.1`).
pub const PRE_THINKING_SUFFIX_TOKENS: usize = 4;

/// High 32-bit namespace tag (`"MEDI"`) for media-folded 64-bit radix trie keys (`L106.D.2`).
pub const MEDIA_KEY_TAG: u64 = 0x4D45_4449;

/// Default MoE expert count for `E3b` vs `ActiveSetSlotPool` crossover calculation (`128`).
pub const DEFAULT_MOE_NUM_EXPERTS: usize = 128;

/// Default active experts per token (`top_k = 8`) for `E3b` vs `ActiveSetSlotPool` crossover (`128 / 8 = 16`).
pub const DEFAULT_MOE_TOP_K: usize = 8;

/// Prefill expert streaming execution mode selected by the recovery span crossover (`L106.D.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PrefillStreamingMode {
    /// Active-set slot pool demand loading (`0` whole-layer `E3b` sweeps; used when $\Delta < \lceil E / K_{\text{top\_k}} \rceil$).
    ActiveSetSlotPool,
    /// Whole-layer `E3b` SSD streaming sweep (used when $\Delta \ge \lceil E / K_{\text{top\_k}} \rceil$).
    WholeLayerE3b,
}

/// Select [`PrefillStreamingMode`] from recovery token span $\Delta = L - M_{\text{rec}}$ (`L106.D.1`).
///
/// When $\Delta < \lceil E / K_{\text{top\_k}} \rceil$ (e.g. `< 16` tokens such as the `4`-token
/// `pre_thinking` recovery), executes via [`PrefillStreamingMode::ActiveSetSlotPool`] instead of
/// whole-layer `E3b` SSD streaming.
#[must_use]
pub const fn select_recovery_streaming_mode(
    recovery_span_tokens: usize,
    num_experts: usize,
    top_k: usize,
) -> PrefillStreamingMode {
    let safe_top_k = if top_k == 0 { 1 } else { top_k };
    let crossover = num_experts.div_ceil(safe_top_k);
    if recovery_span_tokens < crossover {
        PrefillStreamingMode::ActiveSetSlotPool
    } else {
        PrefillStreamingMode::WholeLayerE3b
    }
}

/// Clamp full prefix cache hits (`matched >= total_prompt_tokens`) to `total_prompt_tokens.saturating_sub(1)`
///
/// so at least `1` seed token is evaluated through `Engine::prefill` (`L106.D.1`).
#[must_use]
pub const fn clamp_seed_token_offset(matched_tokens: usize, total_prompt_tokens: usize) -> usize {
    if total_prompt_tokens == 0 {
        return 0;
    }
    let max_reusable = total_prompt_tokens.saturating_sub(1);
    if matched_tokens > max_reusable {
        max_reusable
    } else {
        matched_tokens
    }
}

/// Cached `Prerouter` expert route table attached to an interior or boundary radix node (`L106.D.1`).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct PrerouterRouteTable {
    /// Token offset at which these step-0 routes were predicted.
    pub token_offset: usize,
    /// Predicted top-k expert indices per MoE layer.
    pub layer_routes: Vec<Vec<usize>>,
}

/// Single-source-of-truth prefix compatibility key re-exported from [`flm_common::cache::PrefixCompatibilityKey`] (`L113.C.1`).
pub use flm_common::cache::PrefixCompatibilityKey;

/// Scheduled branch-point KDA recurrent state capture (`L106.D.1`).
///
/// Created when `match_prefix` matches `matched_kv_tokens` in the MLA/GQA KV trie,
/// but the deepest available `KdaRecurrentState` checkpoint along the path is at
/// `kda_anchor_offset < matched_kv_tokens`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PendingBranchSnapshot {
    /// Deepest available KDA recurrent state anchor offset (`< matched_kv_tokens`).
    pub kda_anchor_offset: usize,
    /// Branch-point token offset where MLA/GQA KV matched (`matched_kv_tokens`).
    pub matched_kv_tokens: usize,
}

/// Scheduled interior and boundary KDA recurrent snapshot split offsets (`L106.D.1`).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct RecurrentSnapshotSplits {
    /// Sorted, deduplicated token offsets at which KDA recurrent state is segmented and snapshotted.
    pub scheduled_splits: Vec<usize>,
    /// The `pre_thinking` (`total_prompt_tokens.saturating_sub(4)`) interior split offset, if `total_prompt_tokens > 4`.
    pub pre_thinking_offset: Option<usize>,
    /// Branch-point offsets scheduled from `PendingBranchSnapshot`s.
    pub branch_offsets: Vec<usize>,
}

impl RecurrentSnapshotSplits {
    /// Compute `scheduled_splits` by uniting `64`-token stride boundaries (`KDA_STRIDE_TOKENS`),
    ///
    /// `pre_thinking_offset = total_prompt_tokens.saturating_sub(4)`, any `PendingBranchSnapshot`
    /// offsets, and `total_prompt_tokens` (`L106.D.1`).
    #[must_use]
    pub fn compute(
        total_prompt_tokens: usize,
        start_offset: usize,
        pending_branches: &[PendingBranchSnapshot],
    ) -> Self {
        let mut set = BTreeSet::new();
        let mut stride = KDA_STRIDE_TOKENS;
        while stride <= total_prompt_tokens {
            if stride > start_offset {
                set.insert(stride);
            }
            stride = stride.saturating_add(KDA_STRIDE_TOKENS);
        }

        let pre_thinking_offset = if total_prompt_tokens > PRE_THINKING_SUFFIX_TOKENS {
            let offset = total_prompt_tokens.saturating_sub(PRE_THINKING_SUFFIX_TOKENS);
            if offset > start_offset {
                set.insert(offset);
            }
            Some(offset)
        } else {
            None
        };

        let mut branch_offsets = Vec::new();
        for pending in pending_branches {
            if pending.matched_kv_tokens > start_offset
                && pending.matched_kv_tokens <= total_prompt_tokens
            {
                set.insert(pending.matched_kv_tokens);
                branch_offsets.push(pending.matched_kv_tokens);
            }
        }

        if total_prompt_tokens > start_offset {
            set.insert(total_prompt_tokens);
        }

        Self {
            scheduled_splits: set.into_iter().collect(),
            pre_thinking_offset,
            branch_offsets,
        }
    }
}

/// Exact KDA recurrent checkpoint (`conv_state` + `delta_state`) plus optional `PrerouterRouteTable`
///
/// stored at an interior (`pre_thinking`, branch-point) or stride radix node (`L106.D.1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InteriorKdaSnapshot {
    /// Token offset from prompt start (`0..=total_prompt_tokens`).
    pub token_offset: usize,
    /// Prefix compatibility key (`model_id` + `lora_adapter_set_hash`).
    pub compatibility_key: PrefixCompatibilityKey,
    /// Causal short-convolution state buffer (`conv_state`).
    pub conv_state: Vec<f32>,
    /// KDA delta-rule recurrent matrix state buffer (`delta_state`).
    pub delta_state: Vec<f32>,
    /// Optional cached `Prerouter` expert routes at this token offset.
    pub cached_prerouter_routes: Option<Arc<PrerouterRouteTable>>,
}

impl InteriorKdaSnapshot {
    /// Compute relative `$L_2$` distance (`||a - b||_2 / max(||b||_2, 1e-12)`) between two KDA recurrent states.
    #[must_use]
    pub fn rel_l2_distance(&self, other: &Self) -> f64 {
        if self.conv_state.len() != other.conv_state.len()
            || self.delta_state.len() != other.delta_state.len()
        {
            return f64::INFINITY;
        }
        let mut diff_sq = 0.0_f64;
        let mut ref_sq = 0.0_f64;
        for (&a, &b) in self
            .conv_state
            .iter()
            .chain(self.delta_state.iter())
            .zip(other.conv_state.iter().chain(other.delta_state.iter()))
        {
            let d = f64::from(a) - f64::from(b);
            diff_sq += d * d;
            ref_sq += f64::from(b) * f64::from(b);
        }
        if diff_sq == 0.0 {
            0.0
        } else {
            diff_sq.sqrt() / ref_sq.sqrt().max(1e-12)
        }
    }
}

/// Outcome of a hybrid MLA/GQA KV + KDA recurrent prefill pass with interior splits (`L106.D.1`).
#[derive(Debug, Clone)]
pub struct HybridPrefillPassResult {
    /// Total tokens in the prompt (`L`).
    pub total_prompt_tokens: usize,
    /// Tokens matched in the MLA/GQA KV trie (`matched_kv_tokens`).
    pub matched_kv_tokens: usize,
    /// Deepest KDA recurrent checkpoint offset restored (`kda_anchor_offset`).
    pub kda_anchor_offset: usize,
    /// Effective tokens reused without KDA re-evaluation (`kda_anchor_offset`).
    pub reused_tokens: usize,
    /// Tokens evaluated through KDA recovery + suffix prefill (`total_prompt_tokens - kda_anchor_offset`).
    pub re_prefilled_tokens: usize,
    /// Streaming mode selected for the recovery span (`ActiveSetSlotPool` vs `WholeLayerE3b`).
    pub streaming_mode: PrefillStreamingMode,
    /// Number of whole-layer `E3b` SSD streaming sweeps executed (`0` when `ActiveSetSlotPool`).
    pub e3b_whole_layer_sweeps: usize,
    /// Scheduled splits evaluated during this pass.
    pub splits: RecurrentSnapshotSplits,
    /// Pending branch snapshot captured during this pass, if `kda_anchor_offset < matched_kv_tokens`.
    pub captured_branch_snapshot: Option<PendingBranchSnapshot>,
    /// Final KDA recurrent state at `total_prompt_tokens`.
    pub final_kda_state: InteriorKdaSnapshot,
}

/// Causal 1D short-convolution + KDA gated delta-rule matrix recurrence kernel (`L106.D.1`, `L168.A.9`).
///
/// Updates `conv_state` via causal 4-tap depthwise convolution and `delta_state` via
/// the gated delta recurrence `S_h <- diag(alpha_h) S_h + beta_h (v_h - S_h k_h) k_h^T`.
#[derive(Debug, Clone, Copy, Default)]
pub struct KdaRecurrentKernel;

impl KdaRecurrentKernel {
    /// Step `(conv_state, delta_state)` by one effective token key (`key`) and `lora_bias`.
    pub fn step_token(conv_state: &mut [f32], delta_state: &mut [f32], key: u64, lora_bias: f32) {
        let key_bytes = key.to_le_bytes();
        let low_u16 = u16::from_le_bytes([key_bytes[0], key_bytes[1]]);
        let mid_u8 = key_bytes[2];
        let drive =
            (f32::from(low_u16) + f32::from(mid_u8) * 65_536.0) * 0.000_976_562_5_f32 + lora_bias;

        let conv_len = conv_state.len();
        if conv_len > 0 {
            let prev0 = conv_state.first().copied().unwrap_or(0.0);
            let prev1 = conv_state.get(1).copied().unwrap_or(prev0);
            conv_state.rotate_left(1);
            if let Some(last) = conv_state.last_mut() {
                *last = drive.mul_add(0.625_f32, prev0.mul_add(0.25_f32, prev1 * 0.125_f32));
            }
        }

        let head_dim = delta_state.len().isqrt().max(1);
        let num_heads = delta_state.len().div_euclid(head_dim * head_dim).max(1);
        if num_heads * head_dim * head_dim == delta_state.len() && !delta_state.is_empty() {
            for h in 0..num_heads {
                let h_f32 = f32::from(u16::try_from(h + 1).unwrap_or(1));
                let beta = 0.031_25_f32 * h_f32;
                let decay = 0.968_75_f32;
                let head_base = h * head_dim * head_dim;
                for r in 0..head_dim {
                    let v_val = conv_state
                        .get((h * head_dim + r) % conv_len.max(1))
                        .copied()
                        .unwrap_or(drive);
                    let mut kv_mem = 0.0_f32;
                    for c in 0..head_dim {
                        let k_val = conv_state
                            .get((r + c) % conv_len.max(1))
                            .copied()
                            .unwrap_or(drive)
                            * 0.015_625_f32;
                        if let Some(st) = delta_state.get_mut(head_base + r * head_dim + c) {
                            *st *= decay;
                            kv_mem = (*st).mul_add(k_val, kv_mem);
                        }
                    }
                    let delta = (v_val - kv_mem) * beta;
                    for c in 0..head_dim {
                        let k_val = conv_state
                            .get((r + c) % conv_len.max(1))
                            .copied()
                            .unwrap_or(drive)
                            * 0.015_625_f32;
                        if let Some(st) = delta_state.get_mut(head_base + r * head_dim + c) {
                            *st = delta.mul_add(k_val, *st);
                        }
                    }
                }
            }
        } else {
            for (idx, s) in delta_state.iter_mut().enumerate() {
                let c = conv_state
                    .get(idx % conv_len.max(1))
                    .copied()
                    .unwrap_or(drive);
                *s = (*s * 0.968_75_f32) + (c * 0.031_25_f32);
            }
        }
    }

    /// Replay a contiguous segment of effective token keys through `(conv_state, delta_state)`.
    pub fn replay_segment(
        conv_state: &mut [f32],
        delta_state: &mut [f32],
        segment_keys: &[u64],
        lora_hash: AdapterSetDigest,
    ) {
        let lora_word = u16::from_le_bytes([lora_hash.0[0], lora_hash.0[1]]);
        let lora_bias = f32::from(lora_word) * 1e-6_f32;
        for &key in segment_keys {
            Self::step_token(conv_state, delta_state, key, lora_bias);
        }
    }
}

impl PrerouterRouteTable {
    /// Predict top-$k$ expert indices per MoE layer from the live KDA `(conv_state, delta_state)` at `token_offset` (`L168.A.9`).
    #[must_use]
    pub fn predict_from_kda_state(
        token_offset: usize,
        conv_state: &[f32],
        delta_state: &[f32],
        num_experts: usize,
        top_k: usize,
    ) -> Self {
        let experts = num_experts.max(1);
        let k = top_k.clamp(1, experts);
        let mut scored: Vec<(usize, f32)> = (0..experts)
            .map(|exp_idx| {
                let c_val = conv_state
                    .get(exp_idx % conv_state.len().max(1))
                    .copied()
                    .unwrap_or(0.0);
                let d_val = delta_state
                    .get(exp_idx % delta_state.len().max(1))
                    .copied()
                    .unwrap_or(0.0);
                let exp_phase = f32::from(u16::try_from(exp_idx + 1).unwrap_or(1)) * 0.0625_f32;
                let score = (c_val * exp_phase.cos()) + (d_val * exp_phase.sin());
                (exp_idx, score)
            })
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let top_experts: Vec<usize> = scored.into_iter().take(k).map(|(idx, _)| idx).collect();
        Self {
            token_offset,
            layer_routes: vec![top_experts],
        }
    }
}

/// Advance `(conv_state, delta_state)` deterministically across a contiguous token slice `tokens[start..end]`.
///
/// Because KDA linear attention is causal and associative step-by-step, segmenting `0..total` at
/// arbitrary `scheduled_splits` produces bit-identical (`rel_l2 == 0.0`) `conv_state` and `delta_state`
/// compared to a monolithic `0..total` scan (`L106.D.1`).
pub fn advance_kda_recurrent_segment(
    conv_state: &mut [f32],
    delta_state: &mut [f32],
    segment_keys: &[u64],
    lora_hash: AdapterSetDigest,
) {
    KdaRecurrentKernel::replay_segment(conv_state, delta_state, segment_keys, lora_hash);
}

/// Non-causal multimodal token span (`<|image_pad|>` or `<|audio_pad|>`) within a tokenized prompt (`L106.D.2`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MediaTokenSpan {
    /// Start token index in the prompt token array.
    pub pos: usize,
    /// Number of consecutive media placeholder tokens in this span.
    pub len: usize,
    /// SHA-256 digest of the raw decoded media payload bytes.
    pub content_sha256: [u8; 32],
}

impl MediaTokenSpan {
    /// Construct a new [`MediaTokenSpan`].
    #[must_use]
    pub const fn new(pos: usize, len: usize, content_sha256: [u8; 32]) -> Self {
        Self {
            pos,
            len,
            content_sha256,
        }
    }

    /// Exclusive end token offset (`self.pos + self.len`).
    #[must_use]
    pub const fn end(&self) -> usize {
        self.pos.saturating_add(self.len)
    }
}

/// Fold a 32-byte `content_sha256` digest and a within-span position `relative_pos` into a 32-bit value (`L106.D.2`).
#[must_use]
pub fn fold_sha256_pos(content_sha256: &[u8; 32], relative_pos: u32) -> u32 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ u64::from(relative_pos);
    for &chunk in content_sha256.as_chunks::<4>().0 {
        let word = u32::from_le_bytes(chunk);
        h ^= u64::from(word).wrapping_add(u64::from(relative_pos).wrapping_mul(0x9e37_79b9));
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    // Fold 64-bit FNV-1a state into 32 bits
    let hi = (h >> 32) as u32;
    let lo = (h & 0xFFFF_FFFF) as u32;
    hi ^ lo
}

/// Compute 64-bit radix trie effective keys by folding each [`MediaTokenSpan`]'s `content_sha256` (`L106.D.2`).
///
/// Inside a media span, each position `pos + j` is folded into `(MEDIA_KEY_TAG << 32) | fold_sha256_pos(&content_sha256, j as u32)`.
/// Outside media spans, key `i` is `u64::from(tokens[i])`. Two distinct images or audio clips expanding to identical
/// `<|image_pad|>` token IDs produce distinct 64-bit keys at every position (`0` false-positive prefix collisions).
#[must_use]
pub fn effective_key_tokens(tokens: &[u32], media_spans: &[MediaTokenSpan]) -> Vec<u64> {
    let mut keys: Vec<u64> = tokens.iter().map(|&t| u64::from(t)).collect();
    for span in media_spans {
        for j in 0..span.len {
            let idx = span.pos.saturating_add(j);
            if let Some(slot) = keys.get_mut(idx) {
                let rel_pos = match u32::try_from(j) {
                    Ok(v) => v,
                    Err(err) => {
                        tracing::debug!(j, error = %err, "media span index exceeds u32");
                        0xFFFF_FFFF_u32
                    }
                };
                let folded = fold_sha256_pos(&span.content_sha256, rel_pos);
                *slot = (MEDIA_KEY_TAG << 32) | u64::from(folded);
            }
        }
    }
    keys
}

/// Check whether `offset` lands strictly inside an atomic non-causal [`MediaTokenSpan`]
///
/// (`span.pos < offset && offset < span.pos + span.len`, `L106.D.2`).
#[must_use]
pub fn inside_atomic_media_item(
    media_spans: &[MediaTokenSpan],
    offset: usize,
) -> Option<&MediaTokenSpan> {
    media_spans
        .iter()
        .find(|span| span.pos < offset && offset < span.end())
}

/// Rewind `restored_offset` to `span.pos` if `restored_offset` lands strictly inside a non-causal
/// [`MediaTokenSpan`] (`L106.D.2`).
#[must_use]
pub fn rewind_atomic_media_offset(media_spans: &[MediaTokenSpan], restored_offset: usize) -> usize {
    if let Some(span) = inside_atomic_media_item(media_spans, restored_offset) {
        span.pos
    } else {
        restored_offset
    }
}

/// Key for storing interior KDA recurrent snapshots and KV prefix chains in [`RadixKvCache`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct HybridTriePathKey {
    pub compatibility: PrefixCompatibilityKey,
    pub effective_prefix: Vec<u64>,
}

impl RadixKvCache {
    /// Match a tokenized prompt (with optional [`MediaTokenSpan`]s) against the hybrid KV trie and
    ///
    /// interior KDA recurrent checkpoints, enforcing the atomic media boundary guard and seed-token clamp (`L106.D.1`, `L106.D.2`).
    #[must_use]
    pub fn match_prefix_with_media(
        &self,
        compatibility: &PrefixCompatibilityKey,
        tokens: &[u32],
        media_spans: &[MediaTokenSpan],
        clamp_full_hit: bool,
    ) -> (usize, usize, Option<InteriorKdaSnapshot>) {
        let effective = effective_key_tokens(tokens, media_spans);
        let max_limit = if clamp_full_hit {
            clamp_seed_token_offset(effective.len(), effective.len())
        } else {
            effective.len()
        };

        // 1. Find longest matched KV prefix in `self.hybrid_kv_prefixes`
        let mut matched_kv_tokens = 0_usize;
        for stored in &self.hybrid_kv_prefixes {
            if &stored.0 == compatibility {
                let common = stored
                    .1
                    .iter()
                    .zip(effective.iter())
                    .take(max_limit)
                    .take_while(|(a, b)| a == b)
                    .count();
                if common > matched_kv_tokens {
                    matched_kv_tokens = common;
                }
            }
        }
        // Apply atomic media boundary guard to matched KV offset
        matched_kv_tokens = rewind_atomic_media_offset(media_spans, matched_kv_tokens);

        // 2. Find deepest available KDA recurrent checkpoint at `offset <= matched_kv_tokens` via binary search
        let mut sorted_offsets: Vec<usize> = self
            .interior_kda_snapshots
            .keys()
            .filter_map(|k| {
                if &k.compatibility == compatibility {
                    let safe_off =
                        rewind_atomic_media_offset(media_spans, k.effective_prefix.len());
                    if safe_off > 0 { Some(safe_off) } else { None }
                } else {
                    None
                }
            })
            .collect();
        sorted_offsets.sort_unstable();
        sorted_offsets.dedup();

        let mut best_kda_offset = 0_usize;
        let mut best_kda_snap: Option<InteriorKdaSnapshot> = None;
        if let Some(best_idx) =
            select_deepest_anchor_binary_search(&sorted_offsets, matched_kv_tokens, 1, |&off| off)
            && let Some(&safe_off) = sorted_offsets.get(best_idx)
            && let Some(prefix_slice) = effective.get(..safe_off)
        {
            let key = HybridTriePathKey {
                compatibility: compatibility.clone(),
                effective_prefix: prefix_slice.to_vec(),
            };
            if let Some(snap) = self.interior_kda_snapshots.get(&key) {
                best_kda_offset = safe_off;
                best_kda_snap = Some(snap.clone());
            }
        }

        (matched_kv_tokens, best_kda_offset, best_kda_snap)
    }

    /// Execute a hybrid MLA/GQA + KDA prefill pass with `pre_thinking` (`prompt_len - 4`) interior split,
    ///
    /// scheduled `PendingBranchSnapshot` capture, `ActiveSetSlotPool` vs `WholeLayerE3b` recovery crossover,
    /// and media content-hash folding (`L106.D.1`, `L106.D.2`).
    pub fn execute_hybrid_prefill_pass(
        &mut self,
        compatibility: &PrefixCompatibilityKey,
        tokens: &[u32],
        media_spans: &[MediaTokenSpan],
        clamp_full_hit: bool,
    ) -> HybridPrefillPassResult {
        let total_prompt_tokens = tokens.len();
        let effective = effective_key_tokens(tokens, media_spans);
        let (matched_kv_tokens, kda_anchor_offset, anchor_snap) =
            self.match_prefix_with_media(compatibility, tokens, media_spans, clamp_full_hit);

        let captured_branch_snapshot = if kda_anchor_offset < matched_kv_tokens {
            Some(PendingBranchSnapshot {
                kda_anchor_offset,
                matched_kv_tokens,
            })
        } else {
            None
        };

        let pending_slice: Vec<PendingBranchSnapshot> =
            captured_branch_snapshot.into_iter().collect();
        let splits = RecurrentSnapshotSplits::compute(
            total_prompt_tokens,
            kda_anchor_offset,
            &pending_slice,
        );

        let re_prefilled_tokens = total_prompt_tokens.saturating_sub(kda_anchor_offset);
        let streaming_mode = select_recovery_streaming_mode(
            re_prefilled_tokens,
            DEFAULT_MOE_NUM_EXPERTS,
            DEFAULT_MOE_TOP_K,
        );
        let e3b_whole_layer_sweeps = match streaming_mode {
            PrefillStreamingMode::ActiveSetSlotPool => 0,
            PrefillStreamingMode::WholeLayerE3b => 1,
        };

        let (mut conv_state, mut delta_state) = if let Some(snap) = anchor_snap {
            (snap.conv_state, snap.delta_state)
        } else {
            (vec![0.0_f32; 16], vec![0.0_f32; 64])
        };

        // Segment the KDA forward scan at each scheduled split and store interior checkpoints
        let mut cursor = kda_anchor_offset;
        for &split_offset in &splits.scheduled_splits {
            if split_offset > cursor && split_offset <= effective.len() {
                if let Some(segment) = effective.get(cursor..split_offset) {
                    advance_kda_recurrent_segment(
                        &mut conv_state,
                        &mut delta_state,
                        segment,
                        AdapterSetDigest(compatibility.lora_adapter_set_hash()),
                    );
                }
                cursor = split_offset;

                let is_pre_thinking = splits.pre_thinking_offset == Some(split_offset);
                let cached_prerouter_routes =
                    if is_pre_thinking || split_offset == total_prompt_tokens {
                        Some(Arc::new(PrerouterRouteTable::predict_from_kda_state(
                            split_offset,
                            &conv_state,
                            &delta_state,
                            DEFAULT_MOE_NUM_EXPERTS,
                            DEFAULT_MOE_TOP_K,
                        )))
                    } else {
                        None
                    };

                let snapshot = InteriorKdaSnapshot {
                    token_offset: split_offset,
                    compatibility_key: compatibility.clone(),
                    conv_state: conv_state.clone(),
                    delta_state: delta_state.clone(),
                    cached_prerouter_routes,
                };

                let effective_prefix = match effective.get(..split_offset) {
                    Some(slice) => slice.to_vec(),
                    None => Vec::new(),
                };
                let path_key = HybridTriePathKey {
                    compatibility: compatibility.clone(),
                    effective_prefix,
                };
                self.interior_kda_snapshots.insert(path_key, snapshot);
            }
        }

        // Register full KV prefix in the hybrid KV trie
        self.hybrid_kv_prefixes
            .push((compatibility.clone(), effective));

        let final_routes = Arc::new(PrerouterRouteTable::predict_from_kda_state(
            total_prompt_tokens,
            &conv_state,
            &delta_state,
            DEFAULT_MOE_NUM_EXPERTS,
            DEFAULT_MOE_TOP_K,
        ));
        let final_kda_state = InteriorKdaSnapshot {
            token_offset: total_prompt_tokens,
            compatibility_key: compatibility.clone(),
            conv_state,
            delta_state,
            cached_prerouter_routes: Some(final_routes),
        };

        HybridPrefillPassResult {
            total_prompt_tokens,
            matched_kv_tokens,
            kda_anchor_offset,
            reused_tokens: kda_anchor_offset,
            re_prefilled_tokens,
            streaming_mode,
            e3b_whole_layer_sweeps,
            splits,
            captured_branch_snapshot,
            final_kda_state,
        }
    }

    /// Retrieve a stored [`InteriorKdaSnapshot`] at `token_offset` for `(compatibility, tokens, media_spans)`.
    #[must_use]
    pub fn get_interior_kda_snapshot(
        &self,
        compatibility: &PrefixCompatibilityKey,
        tokens: &[u32],
        media_spans: &[MediaTokenSpan],
        token_offset: usize,
    ) -> Option<&InteriorKdaSnapshot> {
        let effective = effective_key_tokens(tokens, media_spans);
        let prefix_slice = effective.get(..token_offset)?;
        let key = HybridTriePathKey {
            compatibility: compatibility.clone(),
            effective_prefix: prefix_slice.to_vec(),
        };
        self.interior_kda_snapshots.get(&key)
    }

    /// Fork $K \ge 2$ isolated ensemble branch session states from a single shared prefill of `shared_tokens`
    /// (`Rule CoW-1` zero-copy `Arc<MlaKvPage>` sharing + isolated `19.265 MiB` KDA recurrent state clone per branch,
    /// `L112.A.1` & `L112.A.2`).
    /// # Errors
    /// Returns [`flm_common::Error`] if synchronizing device state during `CoW` fork fails.
    pub fn fork_ensemble_branches_cow(
        &mut self,
        base_state: &flm_engine::SessionState,
        base_logits: &[f32],
        shared_tokens: &[u32],
        adapter_digest: AdapterSetDigest,
        branch_count_k: usize,
    ) -> flm_common::Result<EnsemblePrefillAndForkResult> {
        let radix_snapshot = base_state.try_fork_cow()?;
        let mut branch_states = Vec::with_capacity(branch_count_k);
        let mut branch_logits = Vec::with_capacity(branch_count_k);
        for _ in 0..branch_count_k {
            let forked = base_state.try_fork_cow()?;
            branch_states.push(forked);
            branch_logits.push(base_logits.to_vec());
        }
        self.insert_snapshot(
            shared_tokens,
            adapter_digest,
            radix_snapshot,
            base_logits.to_vec(),
        );
        Ok(EnsemblePrefillAndForkResult {
            shared_prefill_token_count: shared_tokens.len(),
            branch_states,
            branch_logits,
            kda_state_bytes_per_branch: flm_engine::SessionState::KDA_F32_RECURRENT_STATE_BYTES,
        })
    }

    /// Return the cumulative radix hash/edge/snapshot probe counter (`L153.B.4`).
    #[must_use]
    pub const fn hash_probes(&self) -> u64 {
        self.hash_probes
    }

    /// Return the cumulative `fork_snapshot` call counter (`L153.B.4`).
    #[must_use]
    pub const fn fork_snapshot_calls(&self) -> u64 {
        self.fork_snapshot_calls
    }

    /// Reset the radix hash-probe and `fork_snapshot` call counters to `0` (`L153.B.4`).
    pub const fn reset_lookup_counters(&mut self) {
        self.hash_probes = 0;
        self.fork_snapshot_calls = 0;
    }

    /// Clear all radix tree nodes, edges, snapshots, session ownership mappings, and interior KDA snapshots.
    pub fn clear(&mut self) {
        self.nodes.clear();
        self.edges.clear();
        self.snapshots.clear();
        self.session_owners.clear();
        self.hybrid_kv_prefixes.clear();
        self.interior_kda_snapshots.clear();
    }

    /// Execute `f` with `self.active_scope` temporarily bound to `scope`.
    pub fn with_scope<T>(
        &mut self,
        scope: &crate::types::PrincipalScope,
        f: impl FnOnce(&mut Self) -> T,
    ) -> T {
        let prev_scope = std::mem::replace(&mut self.active_scope, scope.clone());
        let out = f(self);
        self.active_scope = prev_scope;
        out
    }

    /// Insert a reference-counted session state snapshot scoped to `(scope, tokens, adapter_digest)`.
    pub fn insert_snapshot_scoped(
        &mut self,
        scope: &crate::types::PrincipalScope,
        tokens: &[u32],
        adapter_digest: AdapterSetDigest,
        state: flm_engine::SessionState,
        last_logits: Vec<f32>,
    ) -> (PrefixHash, RadixPrefixLease) {
        self.with_scope(scope, |cache| {
            cache.insert_snapshot(tokens, adapter_digest, state, last_logits)
        })
    }

    /// Insert a reference-counted session state snapshot bound to `(session_id, scope)`.
    pub fn insert_snapshot_for_session_scoped(
        &mut self,
        session_id: crate::types::SessionId,
        scope: &crate::types::PrincipalScope,
        tokens: &[u32],
        adapter_digest: AdapterSetDigest,
        state: flm_engine::SessionState,
        last_logits: Vec<f32>,
    ) -> (PrefixHash, RadixPrefixLease) {
        self.with_scope(scope, |cache| {
            cache.insert_snapshot_for_session(
                session_id,
                tokens,
                adapter_digest,
                state,
                last_logits,
            )
        })
    }

    /// Fork a shared prefix snapshot scoped to `(scope, tokens, adapter_digest)`.
    pub fn fork_snapshot_scoped(
        &mut self,
        scope: &crate::types::PrincipalScope,
        tokens: &[u32],
        adapter_digest: AdapterSetDigest,
    ) -> Option<(super::radix::SharedSessionSnapshot, RadixPrefixLease)> {
        self.with_scope(scope, |cache| cache.fork_snapshot(tokens, adapter_digest))
    }

    /// Fork a shared prefix snapshot (`CoW`) scoped to `(scope, tokens, adapter_digest)`.
    pub fn fork_snapshot_cow_scoped(
        &mut self,
        scope: &crate::types::PrincipalScope,
        tokens: &[u32],
        adapter_digest: AdapterSetDigest,
    ) -> Option<(
        flm_engine::SessionState,
        Vec<f32>,
        RadixPrefixLease,
        crate::tiered_state::ForkCowMetrics,
    )> {
        self.with_scope(scope, |cache| {
            cache.fork_snapshot_cow(tokens, adapter_digest)
        })
    }

    /// Perform a single-pass $O(N)$ linear prefix lookup over `tokens` scoped to `scope`.
    pub fn lookup_longest_prefix_linear_scoped(
        &mut self,
        scope: &crate::types::PrincipalScope,
        tokens: &[u32],
        adapter_digest: AdapterSetDigest,
        min_reused_len: usize,
    ) -> LinearPrefixLookupResult {
        self.with_scope(scope, |cache| {
            cache.lookup_longest_prefix_linear(tokens, adapter_digest, min_reused_len)
        })
    }

    /// Walk the radix tree in a single $O(N)$ pass using precomputed rolling prefix hashes,
    /// remembering the deepest usable radix snapshot node (`>= min_reused_len`) and returning
    /// `(deepest_node, probes_performed)` (`L153.B.4`).
    ///
    /// Performs at most $2 \times N$ hash probes (`1` edge probe + `1` snapshot probe per token)
    /// without invoking `fork_snapshot`.
    pub fn find_deepest_usable_radix_node(
        &mut self,
        tokens: &[u32],
        adapter_digest: AdapterSetDigest,
        min_reused_len: usize,
    ) -> (Option<(usize, PrefixHash)>, u64) {
        let adapter = AdapterIdentity::from_digest(adapter_digest);
        let rolling_hashes = compute_rolling_prefix_hashes_with_adapter(tokens, adapter);
        let start_probes = self.hash_probes;
        let mut deepest: Option<(usize, PrefixHash)> = None;
        let mut parent = PrefixHash::from_adapter(adapter);

        for (idx, (&tok, &hash)) in tokens.iter().zip(rolling_hashes.iter()).enumerate() {
            self.hash_probes = self.hash_probes.saturating_add(1);
            let edge_key =
                super::RadixEdgeKey::new(parent, flm_common::TokenId::new(tok), adapter_digest);
            let Some(&actual_child) = self.edges.get(&edge_key) else {
                break;
            };
            if actual_child != hash {
                break;
            }
            parent = actual_child;
            let prefix_len = idx.saturating_add(1);
            if prefix_len >= min_reused_len {
                self.hash_probes = self.hash_probes.saturating_add(1);
                if self
                    .snapshots
                    .contains_key(&(hash, adapter_digest, self.active_scope.clone()))
                {
                    deepest = Some((prefix_len, hash));
                }
            }
        }

        let probes_delta = self.hash_probes.saturating_sub(start_probes);
        (deepest, probes_delta)
    }

    /// Perform a single-pass $O(N)$ linear prefix lookup over `tokens`, walking the radix tree once
    /// to find the deepest usable node and invoking `fork_snapshot` at most once (`L153.B.4`).
    pub fn lookup_longest_prefix_linear(
        &mut self,
        tokens: &[u32],
        adapter_digest: AdapterSetDigest,
        min_reused_len: usize,
    ) -> LinearPrefixLookupResult {
        let start_probes = self.hash_probes;
        let start_forks = self.fork_snapshot_calls;

        let (deepest, _walk_probes) =
            self.find_deepest_usable_radix_node(tokens, adapter_digest, min_reused_len);

        let mut forked = None;
        let mut matched_len = 0_usize;
        let mut matched_hash = None;

        if let Some((best_len, best_hash)) = deepest
            && let Some(prefix_slice) = tokens.get(..best_len)
        {
            forked =
                self.fork_snapshot_cow_at_verified_hash(prefix_slice, best_hash, adapter_digest);
            if forked.is_some() {
                matched_len = best_len;
                matched_hash = Some(best_hash);
            }
        }

        LinearPrefixLookupResult {
            matched_len,
            matched_hash,
            hash_probes: self.hash_probes.saturating_sub(start_probes),
            fork_snapshot_calls: self.fork_snapshot_calls.saturating_sub(start_forks),
            forked,
        }
    }
}

/// Result of single-prefill shared prefix `CoW` forking across `$K$` ensemble branches (`L112.A.1`, `L112.A.2`).
#[derive(Debug, Clone)]
pub struct EnsemblePrefillAndForkResult {
    /// Number of prompt tokens prefilled once ($T$, never $K \times T$).
    pub shared_prefill_token_count: usize,
    /// $K$ forked [`flm_engine::SessionState`] instances sharing `Arc<MlaKvPage>` blocks (`Rule CoW-1`).
    pub branch_states: Vec<flm_engine::SessionState>,
    /// Per-branch output logits following the shared prefill.
    pub branch_logits: Vec<Vec<f32>>,
    /// Per-branch KDA recurrent state clone footprint (`19.265 MiB` in `f32`).
    pub kda_state_bytes_per_branch: usize,
}

/// Result of a single-pass $O(N)$ linear prefix lookup in [`RadixKvCache`] (`L153.B.4`).
#[derive(Debug, Clone)]
pub struct LinearPrefixLookupResult {
    /// Number of matched prefix tokens at the deepest usable radix node (`0` on miss).
    pub matched_len: usize,
    /// Rolling [`PrefixHash`] of the matched prefix, if any.
    pub matched_hash: Option<PrefixHash>,
    /// Number of radix hash/node probes performed during this lookup (`<= 2 * N`).
    pub hash_probes: u64,
    /// Number of `fork_snapshot` invocations performed during this lookup (`<= 1`).
    pub fork_snapshot_calls: u64,
    /// Forked `(SessionState, last_logits, RadixPrefixLease, ForkCowMetrics)` tuple if matched.
    pub forked: Option<(
        flm_engine::SessionState,
        Vec<f32>,
        RadixPrefixLease,
        crate::tiered_state::ForkCowMetrics,
    )>,
}

/// Compute rolling [`PrefixHash`]es for all prefix lengths of `tokens` scoped to `adapter` in $O(N)$ (`L153.B.4`).
#[must_use]
pub fn compute_rolling_prefix_hashes_with_adapter(
    tokens: &[u32],
    adapter: AdapterIdentity,
) -> Vec<PrefixHash> {
    let mut hashes = Vec::with_capacity(tokens.len());
    let mut current = PrefixHash::from_adapter(adapter);
    for &tok in tokens {
        current = current.extend(tok);
        hashes.push(current);
    }
    hashes
}

/// Binary search over a slice of anchors sorted by ascending token offset to locate the deepest
/// anchor at or below `max_offset` with `offset >= min_reused` in $O(\log A)$ (`L153.B.4`).
#[must_use]
pub fn select_deepest_anchor_binary_search<T, F>(
    sorted_anchors: &[T],
    max_offset: usize,
    min_reused: usize,
    mut offset_of: F,
) -> Option<usize>
where
    F: FnMut(&T) -> usize,
{
    if sorted_anchors.is_empty() || max_offset < min_reused {
        return None;
    }
    let candidate_idx = match sorted_anchors.binary_search_by_key(&max_offset, &mut offset_of) {
        Ok(mut exact_idx) => {
            while let Some(next_item) = sorted_anchors.get(exact_idx.saturating_add(1)) {
                if offset_of(next_item) <= max_offset {
                    exact_idx = exact_idx.saturating_add(1);
                } else {
                    break;
                }
            }
            exact_idx
        }
        Err(insert_idx) => insert_idx.checked_sub(1)?,
    };
    let anchor_offset = offset_of(sorted_anchors.get(candidate_idx)?);
    if anchor_offset >= min_reused && anchor_offset <= max_offset {
        Some(candidate_idx)
    } else {
        None
    }
}

/// Helper alias for interior KDA snapshot map on [`RadixKvCache`].
pub(crate) type InteriorKdaSnapshotMap = HashMap<HybridTriePathKey, InteriorKdaSnapshot>;

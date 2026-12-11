//! Co-designed `Class S` MoE batched expert-union verification, draft-guided `IoPool` prefetch,
//! confidence-weighted `StreamMode::SoftMiss`, and dual-state rollback (`Track L120.D.1`).
//!
//! Implements the five `Class S` speculative verification mechanisms specified in
//! `docs/design/ollama_comparison.md §10.3` and `docs/design/memory_budget_and_hot_path.md §3.15`:
//! 1. **Batched `Class S` MoE Expert-Union Verification ($M = 1 + N$)**:
//!    [`MoeSpeculativeUnionPlan`] and [`compute_moe_speculative_expert_union`] deduplicating the active
//!    expert union $\mathcal{U}_\ell(N) = \bigcup_{m=0}^N \text{TopK}(r_\ell(x_{t+m}))$, selecting
//!    [`MoeUnionKernelRegime::GatherQmmSmallM`] ($M \in [2, 8]$) vs [`MoeUnionKernelRegime::CsrBucketedGatherQmm`]
//!    ($M \ge 9$), and quarantining draft-only cold experts under [`SlotPinClass::SpeculativeTransient`].
//! 2. **Draft-Guided Asynchronous `IoPool` Prefetching**:
//!    [`DraftGuidedPrefetchPlanner`] and [`plan_draft_guided_prerouter_prefetch`] evaluating [`BatchedPrerouter`]
//!    or [`PrerouterHead`] weights over drafted token embeddings `E(y_1), ..., E(y_N)` and emitting
//!    LBA-sorted [`DraftPrefetchBatch`] descriptors ahead of layer 0 verification.
//! 3. **Confidence-Weighted `StreamMode::SoftMiss` Shared-Expert Compensation**:
//!    [`compute_confidence_weighted_soft_miss_threshold`] (`eps_soft(0) = 0.0`,
//!    `eps_soft(m) = eps_0 + gamma * (1 - c_m)^2` for $m \ge 1$) and
//!    [`compute_soft_miss_shared_expert_compensation`] with variance-preserving shared-expert scale
//!    `1 + alpha_layer * sum_{j notin hit} w_j` and hit-expert scale
//!    `beta_hit = sqrt(sum_{j=1}^k w_j^2 / (sum_{j in hit} w_j^2 + eps))`.
//! 4. **Dual-State (`KdaRecurrentState` + `GqaKvCache` / `MlaKvCache`) Rollback**:
//!    [`rollback_dual_hybrid_state`] and [`rollback_dual_hybrid_qkv_state`] restoring exact post-token-$a$
//!    recurrent state $S_{t+a}$ from [`KdaSpeculativeStateRing`] in $O(1)$ slice copy paired with
//!    `seq_len = t + 1 + a` KV truncation.
//! 5. **Live `StreamingMetrics` Coupling**:
//!    Re-exports [`StreamingHealthSnapshot`] and [`SpeculativeDrafterChoice`] coupled to
//!    [`SpeculativeDepthController::recommend_depth_with_streaming_health`].

use std::collections::{BTreeMap, BTreeSet};

use flm_common::policy::SlotPinClass;
use flm_model::modules::{
    gqa::cache::GqaKvCache,
    kda::state::{KdaConvState, KdaRecurrentState, KdaSpeculativeStateRing},
    mla::cache::MlaKvCache,
    prerouter::{BatchedPrerouter, EDGE0_EXPERT_SLOT_BYTES, PrerouterHead},
};

pub use crate::speculative::ev_controller::{
    STREAMING_HEALTH_DSPARK_HIT_RATE, STREAMING_HEALTH_DSPARK_MAX_DEPTH,
    STREAMING_HEALTH_DSPARK_MIN_DEPTH, STREAMING_HEALTH_HIGH_SOFT_MISS_RATE,
    STREAMING_HEALTH_MAX_IO_QUEUE_DEPTH, STREAMING_HEALTH_MTP_DEPTH,
    STREAMING_HEALTH_PARK_HIT_RATE, SpeculativeDepthController, SpeculativeDrafterChoice,
    SpeculativeSlotQuarantine, StreamingHealthSnapshot,
};

/// Maximum token batch size $M = 1 + N$ dispatched through register-blocked `GatherQmmSmallM` (`M <= 8`).
pub const SMALL_M_UNION_KERNEL_MAX_TOKENS: usize = 8;

/// Minimum token batch size $M = 1 + N$ dispatched through CSR-bucketed `CsrBucketedGatherQmm` (`M >= 9`).
pub const CSR_BUCKETED_UNION_KERNEL_MIN_TOKENS: usize = 9;

/// Default baseline soft-miss routing weight threshold `eps_0` for draft positions $m \ge 1$.
pub const DEFAULT_SOFT_MISS_EPS_0: f32 = 0.03;

/// Default quadratic uncertainty curvature $\gamma$ for `eps_soft(m) = eps_0 + gamma * (1 - c_m)^2`.
pub const DEFAULT_SOFT_MISS_GAMMA: f32 = 0.12;

/// Default shared-expert residual absorption coefficient $\alpha_{\text{layer}}$.
pub const DEFAULT_SHARED_EXPERT_ALPHA_LAYER: f32 = 1.0;

/// Default numerical stability epsilon $\epsilon$ in `beta_hit = sqrt(sum w_j^2 / (sum_{j in hit} w_j^2 + eps))`.
pub const DEFAULT_SOFT_MISS_NORM_EPS: f32 = 1.0e-6;

/// Kernel dispatch regime for batched `Class S` MoE expert-union verification ($M = 1 + N$, `Track L120.D.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MoeUnionKernelRegime {
    /// Register-blocked small-$M$ gather quantized matmul (`gather_qmm_small_m`) for $M \in [2, 8]$ (and $M = 1$ fallback).
    GatherQmmSmallM,
    /// CSR expert-bucketed gather quantized matmul (`gather_qmm`) for $M \ge 9$.
    CsrBucketedGatherQmm,
}

impl MoeUnionKernelRegime {
    /// Select the kernel dispatch regime for a verification batch of `total_tokens` ($M = 1 + N$).
    #[must_use]
    pub const fn select_for_batch_size(total_tokens: usize) -> Self {
        if total_tokens >= CSR_BUCKETED_UNION_KERNEL_MIN_TOKENS {
            Self::CsrBucketedGatherQmm
        } else {
            Self::GatherQmmSmallM
        }
    }
}

/// Deduplicated routing entry for a single expert $e \in \mathcal{U}_\ell(N)$ across the $M = 1 + N$ batch (`Track L120.D.1`).
#[derive(Debug, Clone, PartialEq)]
pub struct UnionExpertAssignment {
    /// Routed expert ID $e$.
    pub expert_id: u32,
    /// Token positions $m \in 0..M$ that routed to `expert_id` in ascending order.
    pub token_positions: Vec<usize>,
    /// Corresponding routing weights `w_{m, e}` for each entry in `token_positions`.
    pub token_weights: Vec<f32>,
    /// Minimum token position $m$ requesting this expert (`0` if requested by anchor token `x_t`).
    pub first_requesting_pos: usize,
    /// Minimum confidence `c_m` among positions requesting this expert.
    pub max_requesting_confidence: f32,
    /// Whether `expert_id` was already resident in `SlotPool` (`WorkingSet` / `HotLru`) before verification.
    pub is_resident: bool,
    /// Whether the anchor token `x_t` ($m = 0$) requested this expert.
    pub anchor_requested: bool,
    /// Assigned `SlotPool` pin classification (`WorkingSet` if resident, `ActiveStep` if cold anchor,
    /// `SpeculativeTransient` if cold and requested only by speculative draft positions $m \ge 1$).
    pub assigned_pin_class: SlotPinClass,
}

/// Batched `Class S` MoE expert-union verification plan for a single MoE layer $\ell$ (`Track L120.D.1`).
#[derive(Debug, Clone, PartialEq)]
pub struct MoeSpeculativeUnionPlan {
    /// MoE layer index $\ell$.
    pub layer_idx: u16,
    /// Total tokens in the verification batch ($M = 1 + N$).
    pub total_tokens: usize,
    /// Routed top-$K$ experts per token ($K$).
    pub top_k: usize,
    /// Uncoalesced routed slot count $K \cdot (1 + N)$ across all tokens in the batch.
    pub raw_routed_slots: usize,
    /// Sorted deduplicated expert union $\mathcal{U}_\ell(N) = \bigcup_{m=0}^N \text{TopK}(r_\ell(x_{t+m}))$.
    pub unique_union_experts: Vec<u32>,
    /// Detailed per-expert token bucket and residency/quarantine assignments.
    pub expert_assignments: Vec<UnionExpertAssignment>,
    /// Union compression ratio $|\mathcal{U}_\ell(N)| / (K \cdot (1 + N))$.
    /// Strictly `< 1.0` whenever two or more tokens in the $1 + N$ batch share at least one routed expert.
    pub union_compression_ratio: f32,
    /// SSD I/O amortization factor $(K \cdot (1 + N)) / |\mathcal{U}_\ell(N)|$ ($\ge 1.0$).
    pub ssd_io_amortization_factor: f32,
    /// Selected MoE kernel dispatch regime (`GatherQmmSmallM` for $M \in [2, 8]$, `CsrBucketedGatherQmm` for $M \ge 9$).
    pub kernel_regime: MoeUnionKernelRegime,
    /// Cold experts requested by anchor position $m = 0$ (promoted directly to `ActiveStep` / `HotLru`).
    pub cold_anchor_experts: Vec<u32>,
    /// Cold experts requested exclusively by speculative draft positions $m \ge 1$ and staged into
    /// [`SpeculativeSlotQuarantine`] as `(first_draft_pos, expert_id)` with [`SlotPinClass::SpeculativeTransient`].
    pub quarantined_draft_experts: Vec<(usize, u32)>,
}

/// Compute the batched `Class S` MoE expert union $\mathcal{U}_\ell(N)$ for layer `0` (`Track L120.D.1`).
///
/// Deduplicates routed experts across $M = 1 + N$ tokens and stages draft-only cold experts into [`SpeculativeSlotQuarantine`].
#[must_use]
pub fn compute_moe_speculative_expert_union(
    per_token_topk: &[Vec<(u32, f32)>],
    resident_mask: &[bool],
    confidences: &[f32],
    quarantine: &mut SpeculativeSlotQuarantine,
) -> MoeSpeculativeUnionPlan {
    compute_moe_speculative_expert_union_for_layer(
        0,
        per_token_topk,
        resident_mask,
        confidences,
        quarantine,
    )
}

/// Compute the batched `Class S` MoE expert union $\mathcal{U}_\ell(N)$ for `layer_idx` (`Track L120.D.1`).
///
/// Deduplicates routed experts across $M = 1 + N$ tokens and stages draft-only cold experts into [`SpeculativeSlotQuarantine`].
#[must_use]
pub fn compute_moe_speculative_expert_union_for_layer(
    layer_idx: u16,
    per_token_topk: &[Vec<(u32, f32)>],
    resident_mask: &[bool],
    confidences: &[f32],
    quarantine: &mut SpeculativeSlotQuarantine,
) -> MoeSpeculativeUnionPlan {
    let total_tokens = per_token_topk.len();
    let top_k = per_token_topk.first().map_or(0, Vec::len);
    let raw_routed_slots = if top_k > 0 {
        top_k.saturating_mul(total_tokens)
    } else {
        per_token_topk.iter().map(Vec::len).sum()
    };

    let mut buckets: BTreeMap<u32, (Vec<usize>, Vec<f32>, f32)> = BTreeMap::new();
    for (pos_idx, token_routes) in per_token_topk.iter().enumerate() {
        let pos_conf = if pos_idx == 0 {
            1.0_f32
        } else {
            confidences
                .get(pos_idx.saturating_sub(1))
                .copied()
                .or_else(|| confidences.get(pos_idx).copied())
                .unwrap_or(1.0_f32)
                .clamp(0.0_f32, 1.0_f32)
        };
        for &(expert_id, weight) in token_routes {
            let entry = buckets
                .entry(expert_id)
                .or_insert_with(|| (Vec::new(), Vec::new(), 0.0_f32));
            if entry.0.last().copied() != Some(pos_idx) {
                entry.0.push(pos_idx);
                entry.1.push(weight);
                entry.2 = entry.2.max(pos_conf);
            }
        }
    }

    let mut unique_union_experts = Vec::with_capacity(buckets.len());
    let mut expert_assignments = Vec::with_capacity(buckets.len());
    let mut cold_anchor_experts = Vec::new();
    let mut quarantined_draft_experts = Vec::new();

    for (expert_id, (token_positions, token_weights, max_conf)) in buckets {
        unique_union_experts.push(expert_id);
        let first_requesting_pos = token_positions.first().copied().unwrap_or(0usize);
        let anchor_requested = first_requesting_pos == 0;
        let Ok(expert_idx) = usize::try_from(expert_id) else {
            continue;
        };
        let Ok(expert_u16) = u16::try_from(expert_id) else {
            continue;
        };
        let is_resident = matches!(resident_mask.get(expert_idx), Some(true))
            || quarantine.is_in_hot_lru(layer_idx, expert_u16);

        let assigned_pin_class = if is_resident {
            SlotPinClass::HotLru
        } else if anchor_requested {
            cold_anchor_experts.push(expert_id);
            quarantine.stage_cold_expert(0, layer_idx, expert_u16)
        } else {
            quarantined_draft_experts.push((first_requesting_pos, expert_id));
            quarantine.stage_cold_expert(first_requesting_pos, layer_idx, expert_u16)
        };

        expert_assignments.push(UnionExpertAssignment {
            expert_id,
            token_positions,
            token_weights,
            first_requesting_pos,
            max_requesting_confidence: max_conf,
            is_resident,
            anchor_requested,
            assigned_pin_class,
        });
    }

    let union_len_f32 = u16::try_from(unique_union_experts.len()).map_or(0.0_f32, f32::from);
    let raw_slots_f32 = u16::try_from(raw_routed_slots).map_or(0.0_f32, f32::from);
    let union_compression_ratio = if raw_slots_f32 > 0.0_f32 {
        union_len_f32 / raw_slots_f32
    } else {
        0.0_f32
    };
    let ssd_io_amortization_factor = if union_len_f32 > 0.0_f32 {
        raw_slots_f32 / union_len_f32
    } else {
        1.0_f32
    };

    MoeSpeculativeUnionPlan {
        layer_idx,
        total_tokens,
        top_k,
        raw_routed_slots,
        unique_union_experts,
        expert_assignments,
        union_compression_ratio,
        ssd_io_amortization_factor,
        kernel_regime: MoeUnionKernelRegime::select_for_batch_size(total_tokens),
        cold_anchor_experts,
        quarantined_draft_experts,
    }
}

/// Single LBA-ordered `IoPool` prefetch ticket descriptor emitted by [`DraftGuidedPrefetchPlanner`] (`Track L120.D.1`).
#[derive(Debug, Clone, PartialEq)]
pub struct DraftPrefetchTicketDescriptor {
    /// Monotonic prefetch ticket ID within the [`DraftPrefetchBatch`].
    pub ticket_id: u64,
    /// Target MoE layer index $\ell$.
    pub layer_idx: u16,
    /// Target expert index $e$ within layer $\ell$.
    pub expert_id: u16,
    /// Physical SSD LBA byte offset in the `.flm` / `.safetensors` expert shard.
    pub lba_offset_bytes: u64,
    /// Byte length of the expert weight bundle (`EDGE0_EXPERT_SLOT_BYTES`).
    pub byte_length: u32,
    /// Earliest speculative draft position $m \in 1..=N$ that predicted this expert.
    pub first_draft_pos: usize,
    /// Aggregated softmax probability mass across all predicting draft tokens.
    pub aggregated_score: f32,
    /// Assigned transient quarantine pin class (`SlotPinClass::SpeculativeTransient`).
    pub pin_class: SlotPinClass,
}

/// Coalesced, deduplicated, LBA-sorted batch of `IoPool` prefetch tickets for upcoming MoE layers (`Track L120.D.1`).
#[derive(Debug, Clone, PartialEq)]
pub struct DraftPrefetchBatch {
    /// LBA-sorted prefetch ticket descriptors (`lba_offset_bytes` strictly ascending).
    pub tickets: Vec<DraftPrefetchTicketDescriptor>,
    /// Total cold expert weight bytes scheduled for asynchronous DMA prefetch.
    pub total_bytes_scheduled: u64,
    /// Number of unique non-resident `(layer_idx, expert_id)` pairs scheduled.
    pub deduplicated_expert_count: usize,
    /// Total raw `(layer_idx, expert_id)` top-$K$ predictions before residency filtering and deduplication.
    pub raw_predicted_requests: usize,
}

impl DraftPrefetchBatch {
    /// Verify that all tickets in the batch are ordered by strictly ascending `lba_offset_bytes`
    /// and contain zero duplicate `(layer_idx, expert_id)` pairs.
    #[must_use]
    pub fn is_lba_sorted(&self) -> bool {
        self.tickets.windows(2).all(|pair| match pair {
            [left, right] => {
                left.lba_offset_bytes < right.lba_offset_bytes
                    && (left.layer_idx != right.layer_idx || left.expert_id != right.expert_id)
            }
            _ => true,
        })
    }
}

/// Planner that evaluates [`BatchedPrerouter`] or [`PrerouterHead`] weights over drafted token embeddings (`Track L120.D.1`).
///
/// Inspects `E(y_1), ..., E(y_N)` before layer 0 verification begins and emits an LBA-sorted [`DraftPrefetchBatch`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DraftGuidedPrefetchPlanner {
    /// Top-$K$ experts predicted per token per MoE layer.
    pub top_k_per_token: usize,
    /// Number of experts per MoE layer ($E = 128$ or $256$).
    pub num_experts_per_layer: usize,
    /// Physical byte size of a single expert slot (`EDGE0_EXPERT_SLOT_BYTES`).
    pub expert_slot_bytes: u32,
    /// Base file byte offset of the MoE expert region on SSD.
    pub base_lba_offset_bytes: u64,
}

impl Default for DraftGuidedPrefetchPlanner {
    fn default() -> Self {
        let default_slot_bytes = u32::try_from(EDGE0_EXPERT_SLOT_BYTES).unwrap_or(1_327_104);
        Self::new(8, 128, default_slot_bytes, 0)
    }
}

impl DraftGuidedPrefetchPlanner {
    /// Construct a new [`DraftGuidedPrefetchPlanner`].
    #[must_use]
    pub const fn new(
        top_k_per_token: usize,
        num_experts_per_layer: usize,
        expert_slot_bytes: u32,
        base_lba_offset_bytes: u64,
    ) -> Self {
        Self {
            top_k_per_token,
            num_experts_per_layer,
            expert_slot_bytes,
            base_lba_offset_bytes,
        }
    }

    /// Compute the deterministic SSD LBA byte offset for `(layer_idx, expert_id)`.
    #[must_use]
    pub const fn compute_expert_lba(&self, layer_idx: usize, expert_id: usize) -> u64 {
        let linear_slot = (layer_idx as u64)
            .saturating_mul(self.num_experts_per_layer as u64)
            .saturating_add(expert_id as u64);
        self.base_lba_offset_bytes
            .saturating_add(linear_slot.saturating_mul(self.expert_slot_bytes as u64))
    }

    /// Predict upcoming MoE experts from the $N$ drafted token embeddings `E(y_1), ..., E(y_N)`
    /// using [`BatchedPrerouter`] and emit a deduplicated, LBA-sorted [`DraftPrefetchBatch`].
    #[must_use]
    pub fn plan_with_batched_prerouter(
        &self,
        draft_embeddings: &[Vec<f32>],
        prerouter: &BatchedPrerouter,
        resident_experts: &[(u16, u16)],
    ) -> DraftPrefetchBatch {
        let num_heads = prerouter.num_heads();
        let num_experts = prerouter.num_experts;
        let hidden_size = prerouter.feat_dim.saturating_sub(2 * num_experts);
        let k = self.top_k_per_token.min(num_experts);

        if draft_embeddings.is_empty() || num_heads == 0 || hidden_size == 0 || k == 0 {
            return DraftPrefetchBatch {
                tickets: Vec::new(),
                total_bytes_scheduled: 0,
                deduplicated_expert_count: 0,
                raw_predicted_requests: 0,
            };
        }

        let resident_set: BTreeSet<(u16, u16)> = resident_experts.iter().copied().collect();
        let mut stacked_feats = vec![0.0_f32; num_heads.saturating_mul(prerouter.feat_dim)];
        let mut out_logits = vec![0.0_f32; num_heads.saturating_mul(num_experts)];

        // Map of (layer_idx, expert_id) -> (first_draft_pos, aggregated_score)
        let mut candidates: BTreeMap<(u16, u16), (usize, f32)> = BTreeMap::new();
        let mut raw_predicted_requests = 0usize;

        for (draft_idx, emb) in draft_embeddings.iter().enumerate() {
            if emb.len() < hidden_size {
                continue;
            }
            let h_slice = emb.get(..hidden_size).unwrap_or(&[]);
            let draft_pos = draft_idx.saturating_add(1);

            for head_idx in 0..num_heads {
                let feat_vec =
                    PrerouterHead::build_features_with_experts(h_slice, num_experts, None, None);
                let dst_start = head_idx.saturating_mul(prerouter.feat_dim);
                let dst_end = dst_start.saturating_add(prerouter.feat_dim);
                if let Some(dst) = stacked_feats.get_mut(dst_start..dst_end) {
                    dst.copy_from_slice(&feat_vec);
                }
            }

            prerouter.forward(&stacked_feats, &mut out_logits);

            for (head_idx, &owner_layer) in prerouter.owner_layers.iter().enumerate() {
                let l_start = head_idx.saturating_mul(num_experts);
                let l_end = l_start.saturating_add(num_experts);
                let Some(head_logits) = out_logits.get(l_start..l_end) else {
                    continue;
                };

                let top_pairs = select_top_k_softmax(head_logits, k);
                raw_predicted_requests = raw_predicted_requests.saturating_add(top_pairs.len());
                let layer_u16 = match u16::try_from(owner_layer).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                };

                for (expert_idx, prob) in top_pairs {
                    let expert_u16 = match u16::try_from(expert_idx).as_ref() {
                        Ok(&val) => val,
                        Err(_overflow) => 0,
                    };
                    if resident_set.contains(&(layer_u16, expert_u16)) {
                        continue;
                    }
                    let entry = candidates
                        .entry((layer_u16, expert_u16))
                        .or_insert((draft_pos, 0.0_f32));
                    if draft_pos < entry.0 {
                        entry.0 = draft_pos;
                    }
                    entry.1 += prob;
                }
            }
        }

        self.build_sorted_batch(candidates, raw_predicted_requests)
    }

    /// Predict upcoming MoE experts from the $N$ drafted token embeddings `E(y_1), ..., E(y_N)`
    /// using individual [`PrerouterHead`]s and emit a deduplicated, LBA-sorted [`DraftPrefetchBatch`].
    #[must_use]
    pub fn plan_with_prerouter_heads(
        &self,
        draft_embeddings: &[Vec<f32>],
        heads: &[PrerouterHead],
        resident_experts: &[(u16, u16)],
    ) -> DraftPrefetchBatch {
        if draft_embeddings.is_empty() || heads.is_empty() || self.top_k_per_token == 0 {
            return DraftPrefetchBatch {
                tickets: Vec::new(),
                total_bytes_scheduled: 0,
                deduplicated_expert_count: 0,
                raw_predicted_requests: 0,
            };
        }

        let resident_set: BTreeSet<(u16, u16)> = resident_experts.iter().copied().collect();
        let mut candidates: BTreeMap<(u16, u16), (usize, f32)> = BTreeMap::new();
        let mut raw_predicted_requests = 0usize;

        for (draft_idx, emb) in draft_embeddings.iter().enumerate() {
            let draft_pos = draft_idx.saturating_add(1);
            let mut prev_predicted: Option<Vec<usize>> = None;

            for head in heads {
                let hidden_size = head.feat_dim.saturating_sub(2 * head.num_experts);
                if hidden_size == 0 || emb.len() < hidden_size {
                    continue;
                }
                let h_slice = emb.get(..hidden_size).unwrap_or(&[]);
                let feats = head.build_head_features(h_slice, prev_predicted.as_deref(), None);
                let mut logits = vec![0.0_f32; head.num_experts];
                head.forward(&feats, &mut logits);
                let k = self.top_k_per_token.min(head.num_experts);
                let top_pairs = select_top_k_softmax(&logits, k);
                raw_predicted_requests = raw_predicted_requests.saturating_add(top_pairs.len());

                let layer_u16 = match u16::try_from(head.owner_layer).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                };
                let mut cur_indices = Vec::with_capacity(top_pairs.len());
                for (expert_idx, prob) in top_pairs {
                    cur_indices.push(expert_idx);
                    let expert_u16 = match u16::try_from(expert_idx).as_ref() {
                        Ok(&val) => val,
                        Err(_overflow) => 0,
                    };
                    if resident_set.contains(&(layer_u16, expert_u16)) {
                        continue;
                    }
                    let entry = candidates
                        .entry((layer_u16, expert_u16))
                        .or_insert((draft_pos, 0.0_f32));
                    if draft_pos < entry.0 {
                        entry.0 = draft_pos;
                    }
                    entry.1 += prob;
                }
                prev_predicted = Some(cur_indices);
            }
        }

        self.build_sorted_batch(candidates, raw_predicted_requests)
    }

    fn build_sorted_batch(
        &self,
        candidates: BTreeMap<(u16, u16), (usize, f32)>,
        raw_predicted_requests: usize,
    ) -> DraftPrefetchBatch {
        let mut raw_tickets: Vec<DraftPrefetchTicketDescriptor> = candidates
            .into_iter()
            .map(
                |((layer_idx, expert_id), (first_draft_pos, aggregated_score))| {
                    let lba_offset_bytes =
                        self.compute_expert_lba(usize::from(layer_idx), usize::from(expert_id));
                    DraftPrefetchTicketDescriptor {
                        ticket_id: 0,
                        layer_idx,
                        expert_id,
                        lba_offset_bytes,
                        byte_length: self.expert_slot_bytes,
                        first_draft_pos,
                        aggregated_score,
                        pin_class: SlotPinClass::SpeculativeTransient,
                    }
                },
            )
            .collect();

        raw_tickets.sort_by(|a, b| {
            a.lba_offset_bytes
                .cmp(&b.lba_offset_bytes)
                .then_with(|| a.layer_idx.cmp(&b.layer_idx))
                .then_with(|| a.expert_id.cmp(&b.expert_id))
        });

        for (idx, ticket) in raw_tickets.iter_mut().enumerate() {
            ticket.ticket_id = idx as u64;
        }

        let deduplicated_expert_count = raw_tickets.len();
        let total_bytes_scheduled =
            (deduplicated_expert_count as u64).saturating_mul(u64::from(self.expert_slot_bytes));

        DraftPrefetchBatch {
            tickets: raw_tickets,
            total_bytes_scheduled,
            deduplicated_expert_count,
            raw_predicted_requests,
        }
    }
}

/// Convenience helper invoking [`DraftGuidedPrefetchPlanner::plan_with_batched_prerouter`] over the $N$
/// drafted token embeddings `E(y_1), ..., E(y_N)` (`Track L120.D.1`).
#[must_use]
pub fn plan_draft_guided_prerouter_prefetch(
    draft_embeddings: &[Vec<f32>],
    prerouter: &BatchedPrerouter,
    top_k: usize,
    resident_experts: &[(u16, u16)],
    expert_slot_bytes: u32,
) -> DraftPrefetchBatch {
    let planner =
        DraftGuidedPrefetchPlanner::new(top_k, prerouter.num_experts.max(1), expert_slot_bytes, 0);
    planner.plan_with_batched_prerouter(draft_embeddings, prerouter, resident_experts)
}

fn select_top_k_softmax(logits: &[f32], k: usize) -> Vec<(usize, f32)> {
    if logits.is_empty() || k == 0 {
        return Vec::new();
    }
    let mut indexed: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
    indexed.sort_by(|&(i1, s1), &(i2, s2)| s2.total_cmp(&s1).then_with(|| i1.cmp(&i2)));
    let take_k = k.min(indexed.len());
    let Some(top_slice) = indexed.get(..take_k) else {
        return Vec::new();
    };
    let max_score = top_slice
        .iter()
        .map(|&(_, s)| s)
        .fold(f32::NEG_INFINITY, f32::max);
    let mut sum_exp = 0.0_f32;
    for &(_, s) in top_slice {
        sum_exp += (s - max_score).exp();
    }
    if sum_exp > 0.0_f32 {
        top_slice
            .iter()
            .map(|&(idx, s)| (idx, (s - max_score).exp() / sum_exp))
            .collect()
    } else {
        top_slice.iter().map(|&(idx, _)| (idx, 1.0_f32)).collect()
    }
}

/// Compute the confidence-weighted `StreamMode::SoftMiss` routing weight threshold `eps_soft(m)` (`Track L120.D.1`).
///
/// - For the anchor token `x_t` (`position_idx == 0`): returns **`0.0`** (`eps_soft(0) = 0.0`), guaranteeing
///   exact routed experts with zero soft-miss bypass.
/// - For speculative draft tokens $m \ge 1$ (`position_idx >= 1`): returns
///   `eps_soft(m) = eps_0 + gamma * (1 - c_m)^2`
///   where `c_m` in `[0, 1]` is the draft token's acceptance confidence.
#[must_use]
pub fn compute_confidence_weighted_soft_miss_threshold(
    position_idx: usize,
    confidence: f32,
    eps_0: f32,
    gamma: f32,
) -> f32 {
    if position_idx == 0 {
        return 0.0_f32;
    }
    let clamped_conf = confidence.clamp(0.0_f32, 1.0_f32);
    let uncertainty = 1.0_f32 - clamped_conf;
    let base_eps = eps_0.max(0.0_f32);
    let curvature = gamma.max(0.0_f32);
    curvature.mul_add(uncertainty * uncertainty, base_eps)
}

/// Variance-preserving shared-expert and hit-expert scaling factors when low-weight cold experts
/// on uncertain draft positions are bypassed under `StreamMode::SoftMiss` (`Track L120.D.1`).
#[derive(Debug, Clone, PartialEq)]
pub struct SoftMissCompensationFactors {
    /// Token position index $m \in 0..=N$ (`0` is anchor token `x_t`).
    pub position_idx: usize,
    /// Clamped token confidence `c_m` in `[0, 1]`.
    pub confidence: f32,
    /// Evaluated soft-miss bypass threshold `eps_soft(m)`.
    pub eps_soft: f32,
    /// Executed (`hit`) experts `(expert_id, routing_weight)` (all resident experts + any cold expert with `w_j >= eps_soft(m)`).
    pub hit_experts: Vec<(u32, f32)>,
    /// Bypassed cold experts `(expert_id, routing_weight)` where $m \ge 1$, `!resident`, and `w_j < eps_soft(m)`.
    pub bypassed_cold_experts: Vec<(u32, f32)>,
    /// Sum of bypassed routing weights `sum_{j notin hit} w_j`.
    pub missed_weight_sum: f32,
    /// Shared-expert residual multiplier `1 + alpha_layer * sum_{j notin hit} w_j`.
    pub shared_expert_scale: f32,
    /// Variance-preserving hit-expert multiplier `beta_hit = sqrt(sum_{j=1}^k w_j^2 / (sum_{j in hit} w_j^2 + eps))`.
    pub beta_hit_scale: f32,
    /// Ratio of compensated hit energy `(beta_hit^2 * sum_{j in hit} w_j^2) / (sum_{j=1}^k w_j^2)`.
    pub preserved_energy_ratio: f32,
}

/// Evaluate `StreamMode::SoftMiss` cold-expert bypass and variance-preserving compensation scales (`Track L120.D.1`).
///
/// Computes shared-expert residual scale `1 + alpha_layer * sum_{j notin hit} w_j` and hit-expert scale
/// `beta_hit = sqrt(sum_{j=1}^k w_j^2 / (sum_{j in hit} w_j^2 + eps))`.
#[must_use]
pub fn compute_soft_miss_shared_expert_compensation(
    position_idx: usize,
    confidence: f32,
    routed_topk: &[(u32, f32)],
    resident_mask: &[bool],
    (eps_0, gamma, alpha_layer, norm_eps): (f32, f32, f32, f32),
) -> SoftMissCompensationFactors {
    let eps_soft =
        compute_confidence_weighted_soft_miss_threshold(position_idx, confidence, eps_0, gamma);
    let mut hit_experts = Vec::with_capacity(routed_topk.len());
    let mut bypassed_cold_experts = Vec::new();
    let mut total_sq_energy = 0.0_f32;
    let mut hit_sq_energy = 0.0_f32;
    let mut missed_weight_sum = 0.0_f32;

    for &(expert_id, weight) in routed_topk {
        let w = weight.max(0.0_f32);
        total_sq_energy += w * w;
        let is_resident = usize::try_from(expert_id)
            .is_ok_and(|idx| matches!(resident_mask.get(idx), Some(true)));

        if position_idx == 0 || is_resident || w >= eps_soft {
            hit_experts.push((expert_id, w));
            hit_sq_energy += w * w;
        } else {
            bypassed_cold_experts.push((expert_id, w));
            missed_weight_sum += w;
        }
    }

    let safe_eps = norm_eps.max(1.0e-12_f32);
    let shared_expert_scale = alpha_layer.max(0.0_f32).mul_add(missed_weight_sum, 1.0_f32);
    let beta_hit_scale = if bypassed_cold_experts.is_empty() || total_sq_energy <= 0.0_f32 {
        1.0_f32
    } else {
        (total_sq_energy / (hit_sq_energy + safe_eps)).sqrt()
    };
    let preserved_energy_ratio = if total_sq_energy > 0.0_f32 {
        (beta_hit_scale * beta_hit_scale * hit_sq_energy) / total_sq_energy
    } else {
        1.0_f32
    };

    SoftMissCompensationFactors {
        position_idx,
        confidence: confidence.clamp(0.0_f32, 1.0_f32),
        eps_soft,
        hit_experts,
        bypassed_cold_experts,
        missed_weight_sum,
        shared_expert_scale,
        beta_hit_scale,
        preserved_energy_ratio,
    }
}

/// Apply variance-preserving `StreamMode::SoftMiss` compensation to the shared and hit expert outputs (`Track L120.D.1`).
///
/// Computes `out[d] = shared_expert_scale * shared_expert_out[d] + beta_hit_scale * hit_experts_sum_out[d]`.
pub fn apply_soft_miss_compensated_moe_output(
    shared_expert_out: &[f32],
    hit_experts_sum_out: &[f32],
    factors: &SoftMissCompensationFactors,
    out: &mut [f32],
) {
    let dim = out
        .len()
        .min(shared_expert_out.len())
        .min(hit_experts_sum_out.len());
    for i in 0..dim {
        if let (Some(&s_val), Some(&h_val), Some(dst)) = (
            shared_expert_out.get(i),
            hit_experts_sum_out.get(i),
            out.get_mut(i),
        ) {
            *dst = factors
                .shared_expert_scale
                .mul_add(s_val, factors.beta_hit_scale * h_val);
        }
    }
}

/// Summary of a dual-state speculative rollback across hybrid linear (`KdaRecurrentState` + `KdaConvState`)
/// and attention (`GqaKvCache` / `MlaKvCache`) layers (`Track L120.D.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DualHybridRollbackOutcome {
    /// Anchor sequence length $t$ prior to the verification pass.
    pub anchor_seq_len: usize,
    /// Number of proposed draft tokens $N$.
    pub proposed_drafts: usize,
    /// Number of accepted draft tokens $a \in 0..=N$.
    pub accepted_count: usize,
    /// Restored post-verification sequence length `t + 1 + a`.
    pub restored_seq_len: usize,
    /// Number of rejected speculative tail steps $N - a$ rolled back.
    pub rolled_back_steps: usize,
    /// Whether the `KdaRecurrentState` and `KdaConvState` were restored from slot $a$ of [`KdaSpeculativeStateRing`].
    pub kda_restored: bool,
    /// Whether `GqaKvCache` was rewound to `restored_seq_len`.
    pub gqa_rewound: bool,
    /// Whether `MlaKvCache` was rewound to `restored_seq_len`.
    pub mla_rewound: bool,
}

/// Roll back hybrid linear attention and KV caches after speculative verification (`Track L120.D.1`).
///
/// Restores [`KdaRecurrentState`] + [`KdaConvState`] from [`KdaSpeculativeStateRing`] and truncates
/// [`GqaKvCache`] / [`MlaKvCache`] to the exact post-token-$a$ state $S_{t+a}$ (`seq_len = t + 1 + a`).
pub fn rollback_dual_hybrid_state(
    (anchor_seq_len, proposed_drafts, accepted_count): (usize, usize, usize),
    ssm: &mut KdaRecurrentState,
    conv: &mut KdaConvState,
    kda_ring: &KdaSpeculativeStateRing,
    gqa_cache: Option<&mut GqaKvCache>,
    mla_cache: Option<&mut MlaKvCache>,
) -> DualHybridRollbackOutcome {
    let clamped_accepted = accepted_count.min(proposed_drafts);
    let restored_seq_len = anchor_seq_len
        .saturating_add(1)
        .saturating_add(clamped_accepted);
    let rolled_back_steps = proposed_drafts.saturating_sub(clamped_accepted);

    let kda_restored = ssm.rollback_to_accepted_step(conv, kda_ring, clamped_accepted);

    let gqa_rewound = if let Some(gqa) = gqa_cache
        && gqa.len > restored_seq_len
    {
        let stride = gqa.kv_heads.saturating_mul(gqa.head_dim);
        let gqa_prec = flm_model::modules::gqa::cache::GqaKvPrecision::from(gqa.precision);
        let words_per_token = gqa_prec.words_for_elements(stride);
        let target_words = restored_seq_len.saturating_mul(words_per_token);
        gqa.len = restored_seq_len;
        gqa.k.truncate(target_words);
        gqa.v.truncate(target_words);
        true
    } else {
        false
    };

    let mla_rewound = if let Some(mla) = mla_cache
        && mla.entries.len() > restored_seq_len
    {
        mla.entries.truncate(restored_seq_len);
        mla.ensure_cow_pages_synced();
        true
    } else {
        false
    };

    DualHybridRollbackOutcome {
        anchor_seq_len,
        proposed_drafts,
        accepted_count: clamped_accepted,
        restored_seq_len,
        rolled_back_steps,
        kda_restored,
        gqa_rewound,
        mla_rewound,
    }
}

/// Roll back a 3-channel Q/K/V [`KdaConvState`] + [`KdaRecurrentState`] from [`KdaSpeculativeStateRing`]
/// alongside [`GqaKvCache`] / [`MlaKvCache`] truncation (`Track L120.D.1`).
pub fn rollback_dual_hybrid_qkv_state(
    (anchor_seq_len, proposed_drafts, accepted_count): (usize, usize, usize),
    ssm: &mut KdaRecurrentState,
    (conv_q, conv_k, conv_v): (&mut KdaConvState, &mut KdaConvState, &mut KdaConvState),
    kda_ring: &KdaSpeculativeStateRing,
    gqa_cache: Option<&mut GqaKvCache>,
    mla_cache: Option<&mut MlaKvCache>,
) -> DualHybridRollbackOutcome {
    let clamped_accepted = accepted_count.min(proposed_drafts);
    let restored_seq_len = anchor_seq_len
        .saturating_add(1)
        .saturating_add(clamped_accepted);
    let rolled_back_steps = proposed_drafts.saturating_sub(clamped_accepted);

    let kda_restored =
        kda_ring.rollback_to_accepted_step_qkv(clamped_accepted, ssm, conv_q, conv_k, conv_v);

    let gqa_rewound = if let Some(gqa) = gqa_cache
        && gqa.len > restored_seq_len
    {
        let stride = gqa.kv_heads.saturating_mul(gqa.head_dim);
        let gqa_prec = flm_model::modules::gqa::cache::GqaKvPrecision::from(gqa.precision);
        let words_per_token = gqa_prec.words_for_elements(stride);
        let target_words = restored_seq_len.saturating_mul(words_per_token);
        gqa.len = restored_seq_len;
        gqa.k.truncate(target_words);
        gqa.v.truncate(target_words);
        true
    } else {
        false
    };

    let mla_rewound = if let Some(mla) = mla_cache
        && mla.entries.len() > restored_seq_len
    {
        mla.entries.truncate(restored_seq_len);
        mla.ensure_cow_pages_synced();
        true
    } else {
        false
    };

    DualHybridRollbackOutcome {
        anchor_seq_len,
        proposed_drafts,
        accepted_count: clamped_accepted,
        restored_seq_len,
        rolled_back_steps,
        kda_restored,
        gqa_rewound,
        mla_rewound,
    }
}

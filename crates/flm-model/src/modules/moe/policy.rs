//! Routing policies, dynamic Top-$p$ (`RoutingSpec`), and residency-aware cold-tail bucket pruning (`PrefillTailPolicy`).

use std::sync::{Arc, Mutex};

use flm_common::{ExpertId, LayerIdx};
use flm_stream::{ExpertStore, IoPool, ResidencyManager, residency::COLD_SLOT_PRESSURE_THRESHOLD};

use crate::modules::moe::{
    MoeBlock, MoeRoutingPolicy,
    scratch::{
        WorkerRoutingSlices, ensure_worker_expert_scratch_warmed, with_worker_routing_scratch,
    },
};

impl MoeBlock {
    /// Apply `policy` to `(indices, weights)` in-place with zero heap allocations.
    pub fn apply_routing_policy_in_place(
        indices: &mut Vec<usize>,
        weights: &mut Vec<f32>,
        policy: MoeRoutingPolicy,
    ) {
        let MoeRoutingPolicy::NucleusTopP { p, k_min } = policy else {
            return;
        };
        let len = indices.len().min(weights.len());
        indices.truncate(len);
        weights.truncate(len);
        for i in 1..len {
            let mut j = i;
            while j > 0
                && let (Some(&wj), Some(&wprev)) = (weights.get(j), weights.get(j - 1))
                && wj > wprev
            {
                weights.swap(j, j - 1);
                indices.swap(j, j - 1);
                j -= 1;
            }
        }
        let total_mass: f32 = weights.iter().copied().sum();
        if total_mass <= 0.0 {
            return;
        }
        let (min_prefix, mut cum_mass, mut k_eff) = (k_min.clamp(1, len), 0.0f32, len);
        for (i, &w) in weights.iter().enumerate() {
            cum_mass += w;
            if i + 1 >= min_prefix && (cum_mass / total_mass) >= p {
                k_eff = i + 1;
                break;
            }
        }
        indices.truncate(k_eff);
        weights.truncate(k_eff);
        let retained_mass: f32 = weights.iter().copied().sum();
        if retained_mass > 0.0 {
            let inv = 1.0 / retained_mass;
            for w in &mut *weights {
                *w *= inv;
            }
        }
    }

    /// Weight-thresholded soft-miss tail elision (`docs/design/memory_budget_and_hot_path.md` §3.7).
    pub fn apply_soft_miss_tail_elision(
        indices: &mut Vec<usize>,
        weights: &mut Vec<f32>,
        is_resident: impl Fn(usize) -> bool,
        epsilon_miss_mass: f32,
        min_resident_k: usize,
    ) -> bool {
        let len = indices.len().min(weights.len());
        let (mut k_hit, mut hit_mass, mut m_miss) = (0usize, 0.0f32, 0.0f32);
        for (&exp_id, &w) in indices.iter().zip(weights.iter()).take(len) {
            if is_resident(exp_id) {
                k_hit += 1;
                hit_mass += w;
            } else {
                m_miss += w;
            }
        }
        if !(m_miss > 0.0
            && m_miss <= epsilon_miss_mass
            && k_hit >= min_resident_k
            && hit_mass > 0.0)
        {
            return false;
        }
        let (inv_hit_mass, mut write_idx) = (1.0 / hit_mass, 0usize);
        for read_idx in 0..len {
            let (Some(&expert_id), Some(&read_w)) = (indices.get(read_idx), weights.get(read_idx))
            else {
                continue;
            };
            if is_resident(expert_id) {
                if let (Some(dst_idx), Some(dst_w)) =
                    (indices.get_mut(write_idx), weights.get_mut(write_idx))
                {
                    *dst_idx = expert_id;
                    *dst_w = read_w * inv_hit_mass;
                }
                write_idx += 1;
            }
        }
        indices.truncate(write_idx);
        weights.truncate(write_idx);
        true
    }
}

/// Default cumulative router probability mass threshold $p$ for Class S (`0.92`).
pub const DEFAULT_CLASS_S_TOP_P_EXPERTS: f32 = 0.92;
/// Default minimum experts per token (`min_k = 2`) for Class S dynamic Top-$p$ routing.
pub const DEFAULT_CLASS_S_MIN_K: usize = 2;
/// Default maximum experts per token (`max_k = 6`) for Class S dynamic Top-$p$ routing.
pub const DEFAULT_CLASS_S_MAX_K: usize = 6;
/// Default residency-aware locality bias $\delta$ (`0.15`) applied to resident experts under slot pressure.
pub const DEFAULT_CLASS_S_LOCALITY_BIAS_DELTA: f32 = 0.15;
/// Default maximum cold experts loaded per MoE layer in Class S (`24`).
pub const DEFAULT_CLASS_S_MAX_COLD_EXPERTS_PER_LAYER: usize = 24;
/// Default singleton miss weight floor (`0.035`) below which a 1-token cold expert bucket is pruned.
pub const DEFAULT_CLASS_S_SINGLETON_MISS_WEIGHT_FLOOR: f32 = 0.035;

/// Dynamic Top-$p$ (`RoutingSpec`) expert routing configuration (`L83.A.9`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoutingSpec {
    /// Cumulative gate probability mass threshold $p \in (0.0, 1.0]$. `None` preserves exact Top-$k$.
    pub top_p_experts: Option<f32>,
    /// Minimum experts retained per token ($k_{\min} \ge 1$).
    pub min_k: usize,
    /// Maximum experts retained per token ($k_{\max} \le \text{top\_k}$).
    pub max_k: usize,
    /// Bounded additive logit bias $\delta$ applied before selection to currently resident experts
    /// when `residency.cold_slot_pressure > COLD_SLOT_PRESSURE_THRESHOLD` (`0.85`).
    pub locality_bias_delta: f32,
}

impl Default for RoutingSpec {
    fn default() -> Self {
        Self::default_class_r()
    }
}

impl RoutingSpec {
    /// Default Class R routing policy (`top_p_experts: None`, `locality_bias_delta: 0.0`),
    /// preserving 100% bit-identical baseline Top-$k$ routing.
    #[must_use]
    pub const fn default_class_r() -> Self {
        Self {
            top_p_experts: None,
            min_k: 1,
            max_k: usize::MAX,
            locality_bias_delta: 0.0,
        }
    }

    /// Default Class S streaming routing policy (`top_p_experts: Some(0.92)`, `min_k: 2`, `max_k: 6`, `locality_bias_delta: 0.15`).
    #[must_use]
    pub const fn default_class_s() -> Self {
        Self {
            top_p_experts: Some(DEFAULT_CLASS_S_TOP_P_EXPERTS),
            min_k: DEFAULT_CLASS_S_MIN_K,
            max_k: DEFAULT_CLASS_S_MAX_K,
            locality_bias_delta: DEFAULT_CLASS_S_LOCALITY_BIAS_DELTA,
        }
    }

    /// Construct from raw `[engine.moe]` scalar parameters.
    #[must_use]
    pub const fn from_raw_config(
        top_p_experts: Option<f32>,
        min_k: usize,
        max_k: usize,
        locality_bias_delta: f32,
    ) -> Self {
        Self {
            top_p_experts,
            min_k,
            max_k,
            locality_bias_delta,
        }
    }

    /// Returns `true` when this spec is identical to baseline exact Top-$k$ routing.
    #[must_use]
    pub fn is_exact_top_k(&self, block_top_k: usize) -> bool {
        self.top_p_experts.is_none()
            && self.max_k >= block_top_k
            && self.locality_bias_delta.abs() <= f32::EPSILON
    }
}

/// Residency-aware cold-tail bucket pruning policy (`PrefillTailPolicy`) (`L83.A.9`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PrefillTailPolicy {
    /// Maximum number of unique non-resident (`Absent`) experts permitted to trigger NVMe loads per layer.
    pub max_cold_experts_per_layer: usize,
    /// Minimum aggregate gate weight (`sum(w)`) required for a singleton (`count == 1`) cold expert bucket.
    pub singleton_miss_weight_floor: f32,
}

impl Default for PrefillTailPolicy {
    fn default() -> Self {
        Self::disabled()
    }
}

impl PrefillTailPolicy {
    /// Disabled tail pruning policy (`Class R` default), preserving 100% bit-identical routing.
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            max_cold_experts_per_layer: usize::MAX,
            singleton_miss_weight_floor: 0.0,
        }
    }

    /// Default Class S tail pruning policy (`max_cold_experts_per_layer: 24`, `singleton_miss_weight_floor: 0.035`).
    #[must_use]
    pub const fn default_class_s() -> Self {
        Self {
            max_cold_experts_per_layer: DEFAULT_CLASS_S_MAX_COLD_EXPERTS_PER_LAYER,
            singleton_miss_weight_floor: DEFAULT_CLASS_S_SINGLETON_MISS_WEIGHT_FLOOR,
        }
    }

    /// Construct from raw `[engine.moe]` scalar parameters.
    #[must_use]
    pub const fn from_raw_config(
        max_cold_experts_per_layer: usize,
        singleton_miss_weight_floor: f32,
    ) -> Self {
        Self {
            max_cold_experts_per_layer,
            singleton_miss_weight_floor,
        }
    }

    /// Returns `true` when cold-tail pruning is disabled.
    #[must_use]
    pub fn is_disabled(&self) -> bool {
        self.max_cold_experts_per_layer == usize::MAX && self.singleton_miss_weight_floor <= 0.0
    }
}

/// Telemetry recorded during a single layer's windowed streaming CSR `MoE` execution (`L83.A.7` / `L83.A.9`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WindowedBatchTelemetry {
    /// Peak simultaneously pinned slots in `ResidencyManager` across the entire layer pass.
    pub peak_pinned_slots: usize,
    /// Number of `StreamError::SlotExhausted` errors encountered (must be `0`).
    pub slot_exhausted_errors: usize,
    /// Number of unique non-resident (`Absent`) experts loaded from storage across all windows.
    pub unique_cold_expert_loads: usize,
    /// Number of active experts that were already `Resident(SlotId)` and executed immediately.
    pub resident_bucket_count: usize,
    /// Number of LBA-ordered windows executed for `missing_buckets`.
    pub window_count: usize,
    /// File-byte offsets (`LBA`) of missing experts within each executed window, in issue order.
    pub window_offsets: Vec<Vec<u64>>,
    /// Number of cold expert buckets pruned by `PrefillTailPolicy`.
    pub pruned_cold_expert_buckets: usize,
}

/// Shared Class S streaming context attached to a [`MoeBlock`] for windowed execution (`L83.A.7`).
#[derive(Debug, Clone)]
pub struct SharedMoeStreamingContext {
    /// Shared cross-layer `ResidencyManager`.
    pub residency: Arc<Mutex<ResidencyManager>>,
    /// Optional `ExpertStore` for LBA byte-offset lookups and parallel `prefetch_window` reads.
    pub store: Option<Arc<ExpertStore>>,
    /// Optional `IoPool` for parallel `pread` window loading.
    pub io_pool: Option<Arc<IoPool>>,
    /// Telemetry from the most recent `forward_batch` execution.
    pub last_telemetry: Arc<Mutex<WindowedBatchTelemetry>>,
}

impl SharedMoeStreamingContext {
    /// Create a new shared Class S streaming context.
    #[must_use]
    pub fn new(
        residency: Arc<Mutex<ResidencyManager>>,
        store: Option<Arc<ExpertStore>>,
        io_pool: Option<Arc<IoPool>>,
    ) -> Self {
        Self {
            residency,
            store,
            io_pool,
            last_telemetry: Arc::new(Mutex::new(WindowedBatchTelemetry::default())),
        }
    }

    /// Snapshot telemetry from the most recent batched forward pass.
    #[must_use]
    pub fn latest_telemetry(&self) -> WindowedBatchTelemetry {
        match self.last_telemetry.lock() {
            Ok(guard) => guard.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        }
    }
}

impl MoeBlock {
    /// Set the layer index for `ResidencyManager` and `ExpertStore` lookups.
    #[must_use]
    pub fn with_layer_id(mut self, layer_id: LayerIdx) -> Self {
        self.layer_id = layer_id;
        self
    }

    /// Set the dynamic Top-$p$ (`RoutingSpec`) policy (`L83.A.9`).
    #[must_use]
    pub fn with_routing_spec(mut self, routing_spec: RoutingSpec) -> Self {
        self.routing_spec = routing_spec;
        self
    }

    /// Set the residency-aware cold-tail bucket pruning policy (`PrefillTailPolicy`) (`L83.A.9`).
    #[must_use]
    pub fn with_prefill_tail_policy(mut self, policy: PrefillTailPolicy) -> Self {
        self.prefill_tail_policy = policy;
        self
    }

    /// Attach a Class S streaming residency context (`L83.A.7`).
    #[must_use]
    pub fn with_streaming_context(mut self, ctx: SharedMoeStreamingContext) -> Self {
        self.streaming_context = Some(ctx);
        self
    }

    /// Route a batch of `num_tokens` tokens applying [`RoutingSpec`] (locality bias + dynamic Top-$p$
    /// truncation) and [`PrefillTailPolicy`] (cold-tail singleton & budget pruning with per-token
    /// surviving gate weight re-normalization so surviving weights sum to `1.0`).
    #[must_use]
    pub fn route_batch_with_policies(
        &self,
        x_batch: &[f32],
        num_tokens: usize,
        residency: Option<&ResidencyManager>,
    ) -> Vec<(Vec<usize>, Vec<f32>)> {
        route_tokens_internal(self, x_batch, num_tokens, residency).0
    }
}

/// Type alias for routed expert indices and weights across a batch of tokens.
pub type TokenRoutes = Vec<(Vec<usize>, Vec<f32>)>;

fn route_single_token_with_policy(
    block: &MoeBlock,
    x_tok: &[f32],
    residency: Option<&ResidencyManager>,
    apply_locality_bias: bool,
    scratch: &mut WorkerRoutingSlices<'_>,
    dst: &mut (Vec<usize>, Vec<f32>),
) {
    dst.0.clear();
    dst.1.clear();
    block.compute_router_logits(x_tok, scratch.logits);

    if apply_locality_bias && let Some(res) = residency {
        let delta = block.routing_spec.locality_bias_delta;
        for (exp_id, logit) in scratch.logits.iter_mut().enumerate() {
            if res.is_resident(block.layer_id, ExpertId::new(exp_id)) {
                *logit += delta;
            }
        }
    }

    block.route_topk_into(
        scratch.logits,
        scratch.indices,
        scratch.weights,
        scratch.router,
    );

    if block.routing_spec.is_exact_top_k(block.top_k) && block.prefill_tail_policy.is_disabled() {
        dst.0.extend_from_slice(scratch.indices);
        dst.1.extend_from_slice(scratch.weights);
        return;
    }

    let mut pair_count = 0usize;
    for (&idx, &w) in scratch.indices.iter().zip(scratch.weights.iter()) {
        if idx < block.num_experts
            && w > 0.0
            && let Some(slot) = scratch.pairs.get_mut(pair_count)
        {
            *slot = (idx, w);
            pair_count += 1;
        }
    }
    let Some(active_pairs) = scratch.pairs.get_mut(..pair_count) else {
        return;
    };
    active_pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let max_k = block
        .routing_spec
        .max_k
        .clamp(1, block.top_k)
        .min(active_pairs.len());
    let min_k = block.routing_spec.min_k.clamp(1, max_k);
    let capped_pairs = active_pairs.get(..max_k).unwrap_or(&[]);

    let total_mass: f32 = capped_pairs.iter().map(|&(_, w)| w).sum();
    let kept_len = if let Some(top_p) = block.routing_spec.top_p_experts {
        if total_mass > 0.0 {
            let mut cum_prob = 0.0f32;
            let mut count = 0usize;
            for &(_, w) in capped_pairs {
                cum_prob += w / total_mass;
                count += 1;
                if count >= min_k && cum_prob >= top_p {
                    break;
                }
            }
            count.clamp(min_k, capped_pairs.len())
        } else {
            capped_pairs.len()
        }
    } else {
        capped_pairs.len()
    };
    let kept_pairs = capped_pairs.get(..kept_len).unwrap_or(&[]);

    let norm_sum: f32 = kept_pairs.iter().map(|&(_, w)| w).sum();
    if norm_sum > 0.0 {
        let scale = if block.norm_topk {
            block.routed_scaling / norm_sum
        } else {
            1.0
        };
        for &(idx, w) in kept_pairs {
            dst.0.push(idx);
            dst.1.push(w * scale);
        }
    }
}

/// Apply per-token `RoutingSpec` and batch-wide `PrefillTailPolicy`, returning `(per_token_routes, pruned_cold_buckets)`.
pub(crate) fn route_tokens_internal(
    block: &MoeBlock,
    x_batch: &[f32],
    num_tokens: usize,
    residency: Option<&ResidencyManager>,
) -> (TokenRoutes, usize) {
    let apply_locality_bias = residency.is_some_and(|res| {
        block.routing_spec.locality_bias_delta > 0.0
            && res.cold_slot_pressure() > COLD_SLOT_PRESSURE_THRESHOLD
    });

    let mut token_routes: TokenRoutes = std::iter::repeat_with(|| {
        (
            Vec::with_capacity(block.top_k),
            Vec::with_capacity(block.top_k),
        )
    })
    .take(num_tokens)
    .collect();
    if num_tokens > 1 {
        ensure_worker_expert_scratch_warmed(block, num_tokens);
        flm_common::parallel_scoped::scoped_chunks_mut(&mut token_routes, 1, |tok_idx, slot| {
            let (Some(x_tok), Some(dst)) = (
                x_batch.get(tok_idx * block.hidden_size..(tok_idx + 1) * block.hidden_size),
                slot.first_mut(),
            ) else {
                return;
            };
            with_worker_routing_scratch(
                block.num_experts,
                block.n_group,
                block.top_k,
                |mut tok_scratch| {
                    route_single_token_with_policy(
                        block,
                        x_tok,
                        residency,
                        apply_locality_bias,
                        &mut tok_scratch,
                        dst,
                    );
                },
            );
        });
    } else {
        for (tok_idx, dst) in token_routes.iter_mut().enumerate() {
            let Some(x_tok) =
                x_batch.get(tok_idx * block.hidden_size..(tok_idx + 1) * block.hidden_size)
            else {
                continue;
            };
            with_worker_routing_scratch(
                block.num_experts,
                block.n_group,
                block.top_k,
                |mut tok_scratch| {
                    route_single_token_with_policy(
                        block,
                        x_tok,
                        residency,
                        apply_locality_bias,
                        &mut tok_scratch,
                        dst,
                    );
                },
            );
        }
    }

    let pruned_cold_buckets = prune_cold_prefill_tail(block, residency, &mut token_routes);

    (token_routes, pruned_cold_buckets)
}

fn prune_cold_prefill_tail(
    block: &MoeBlock,
    residency: Option<&ResidencyManager>,
    token_routes: &mut TokenRoutes,
) -> usize {
    let mut pruned_cold_buckets = 0usize;
    if !block.prefill_tail_policy.is_disabled()
        && let Some(res) = residency
    {
        let mut bucket_counts = vec![0usize; block.num_experts];
        let mut bucket_weight_sums = vec![0.0f32; block.num_experts];
        let mut sole_expert_lock = vec![false; block.num_experts];

        for (idxs, weights) in &*token_routes {
            if idxs.len() == 1
                && let Some(&first_exp) = idxs.first()
                && let Some(lock) = sole_expert_lock.get_mut(first_exp)
            {
                *lock = true;
            }
            for (&exp_id, &w) in idxs.iter().zip(weights.iter()) {
                if let Some(cnt) = bucket_counts.get_mut(exp_id) {
                    *cnt += 1;
                }
                if let Some(sum) = bucket_weight_sums.get_mut(exp_id) {
                    *sum += w;
                }
            }
        }

        let mut dropped_expert = vec![false; block.num_experts];

        for exp_id in 0..block.num_experts {
            let is_singleton = bucket_counts.get(exp_id).copied() == Some(1);
            let not_locked = sole_expert_lock.get(exp_id).copied() != Some(true);
            let under_floor = bucket_weight_sums.get(exp_id).copied().unwrap_or(0.0)
                < block.prefill_tail_policy.singleton_miss_weight_floor;
            if is_singleton
                && not_locked
                && !res.is_resident(block.layer_id, ExpertId::new(exp_id))
                && under_floor
            {
                if let Some(dropped) = dropped_expert.get_mut(exp_id) {
                    *dropped = true;
                }
                pruned_cold_buckets += 1;
            }
        }

        sole_expert_lock.fill(false);
        for (idxs, _) in &*token_routes {
            let surviving: Vec<usize> = idxs
                .iter()
                .copied()
                .filter(|&e| dropped_expert.get(e).copied() != Some(true))
                .collect();
            if surviving.len() == 1
                && let Some(&first_exp) = surviving.first()
                && let Some(lock) = sole_expert_lock.get_mut(first_exp)
            {
                *lock = true;
            }
        }

        let mut cold_candidates: Vec<(usize, f32)> = (0..block.num_experts)
            .filter(|&exp_id| {
                bucket_counts.get(exp_id).is_some_and(|&c| c > 0)
                    && dropped_expert.get(exp_id).copied() != Some(true)
                    && !res.is_resident(block.layer_id, ExpertId::new(exp_id))
            })
            .map(|exp_id| {
                (
                    exp_id,
                    bucket_weight_sums.get(exp_id).copied().unwrap_or(0.0),
                )
            })
            .collect();

        if cold_candidates.len() > block.prefill_tail_policy.max_cold_experts_per_layer {
            let excess =
                cold_candidates.len() - block.prefill_tail_policy.max_cold_experts_per_layer;
            cold_candidates.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)));

            let mut dropped_so_far = 0usize;
            for (cand_exp, _) in cold_candidates {
                if dropped_so_far >= excess {
                    break;
                }
                let would_orphan_token = token_routes.iter().any(|(idxs, _)| {
                    idxs.contains(&cand_exp)
                        && idxs
                            .iter()
                            .filter(|&&e| {
                                e != cand_exp && dropped_expert.get(e).copied() != Some(true)
                            })
                            .count()
                            == 0
                });
                if !would_orphan_token {
                    if let Some(dropped) = dropped_expert.get_mut(cand_exp) {
                        *dropped = true;
                    }
                    dropped_so_far += 1;
                    pruned_cold_buckets += 1;
                }
            }
        }

        for (idxs, weights) in token_routes {
            let mut new_idxs = Vec::with_capacity(idxs.len());
            let mut new_weights = Vec::with_capacity(weights.len());
            for (&exp_id, &w) in idxs.iter().zip(weights.iter()) {
                if dropped_expert.get(exp_id).copied() != Some(true) {
                    new_idxs.push(exp_id);
                    new_weights.push(w);
                }
            }
            if new_idxs.is_empty()
                && let Some(&first_exp) = idxs.first()
            {
                new_idxs.push(first_exp);
                new_weights.push(1.0);
            } else {
                let sum: f32 = new_weights.iter().copied().sum();
                if sum > 0.0 {
                    let inv = 1.0 / sum;
                    for w in &mut new_weights {
                        *w *= inv;
                    }
                }
            }
            *idxs = new_idxs;
            *weights = new_weights;
        }
    }

    pruned_cold_buckets
}

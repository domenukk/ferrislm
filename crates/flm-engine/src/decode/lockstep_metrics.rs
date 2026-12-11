//! Weight-traffic accounting for a lockstep $M$-branch decode step (`L112.A.1`, `L164.E.1`).
//!
//! Every number is derived from the loaded [`Model`] (resident projection bytes, the model's expert
//! bundle size) and from the routing each branch actually recorded during the step. Nothing is
//! estimated: routed expert reads only count experts a branch really selected. Embedding row
//! gathers are not counted; they read one row per token rather than a weight matrix.

use flm_model::model::Model;

use super::{HeterogeneousBranchSlot, extend_routed_experts_for_session_layer};

/// How a lockstep step executed its branches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LockstepExecution {
    /// GPU batched multi-session path (`L172.C.2`): shared embeddings, per-layer attention/MLP
    /// projections, deduplicated `MoE` expert unions (`gather_qmm_small_m`), and `lm_head` each
    /// read their weights once across the batch while applying per-slot `RoPE`, KV cache updates,
    /// and attention over each branch's `KvViewTable` position.
    BatchedGpuAllWeights,
    /// Host path: the embedding gather and the `lm_head` projection ran once for the whole batch,
    /// the decoder layers ran once per branch.
    SharedEmbeddingAndHead,
    /// Every branch ran an independent full decode step.
    PerBranchDecode,
}

impl LockstepExecution {
    /// Number of times each decoder layer's non-routed weights were read for `active_m` branches.
    #[must_use]
    pub const fn dense_weight_reads_per_layer(self, active_m: usize) -> usize {
        match self {
            Self::BatchedGpuAllWeights => 1,
            Self::SharedEmbeddingAndHead | Self::PerBranchDecode => active_m,
        }
    }

    /// Number of times the `lm_head` weights were read for `active_m` branches.
    #[must_use]
    pub const fn lm_head_weight_reads(self, active_m: usize) -> usize {
        match self {
            Self::BatchedGpuAllWeights | Self::SharedEmbeddingAndHead => 1,
            Self::PerBranchDecode => active_m,
        }
    }

    /// Whether routed `MoE` expert reads are deduplicated across the `active_m` branches.
    #[must_use]
    pub const fn deduplicates_routed_experts(self) -> bool {
        matches!(self, Self::BatchedGpuAllWeights)
    }
}

/// Telemetry from a lockstep $M$-branch decode step (`L112.A.1`, `L112.A.2`, `L164.E.1`).
#[derive(Debug, Clone, PartialEq)]
pub struct LockstepDecodeMetrics {
    /// Number of active branches $M$ stepped in lockstep.
    pub active_branches_m: usize,
    /// Position `p_m` each branch decoded at, after any context shift.
    pub pos_offsets: Vec<u32>,
    /// KV length each branch attended over (equal to its position: caches are truncated to `p_m`).
    pub seq_lens: Vec<u32>,
    /// Execution path the step took.
    pub execution: LockstepExecution,
    /// Times each decoder layer's non-routed weights were read (decoder layers run per branch: `M`).
    pub dense_weight_reads_per_layer: usize,
    /// Times the `lm_head` weights were read (`1` when shared across branches, else `M`).
    pub lm_head_weight_reads: usize,
    /// Distinct routed experts selected across all branches, per layer.
    pub unique_routed_experts_per_layer: Vec<usize>,
    /// Routed expert selections summed over branches, per layer (what per-branch layers read).
    pub naive_routed_expert_slots_per_layer: Vec<usize>,
    /// Weight bytes read by the path that ran.
    pub total_weight_bytes_read: u64,
    /// Weight bytes one $M=1$ decode step reads with full top-$k$ routing in every `MoE` layer.
    pub single_branch_weight_bytes: u64,
    /// Weight bytes $M$ independent decode steps would read with the same per-branch routing.
    pub separate_m1_total_weight_bytes: u64,
    /// `separate_m1_total_weight_bytes / total_weight_bytes_read`.
    pub throughput_speedup_factor: f64,
}

/// `2^32` as `f64`, the weight of the high 32 bits in [`u64_to_f64`].
const HIGH_WORD_SCALE: f64 = 4_294_967_296.0;

/// Convert `v` to `f64` without the `u32` range limit (rounds above `2^53`).
fn u64_to_f64(v: u64) -> f64 {
    let [b0, b1, b2, b3, b4, b5, b6, b7] = v.to_le_bytes();
    let low = u32::from_le_bytes([b0, b1, b2, b3]);
    let high = u32::from_le_bytes([b4, b5, b6, b7]);
    f64::from(high).mul_add(HIGH_WORD_SCALE, f64::from(low))
}

fn usize_to_u64(v: usize, what: &str) -> flm_common::Result<u64> {
    u64::try_from(v).map_err(|err| {
        flm_common::Error::InvalidShape(format!("lockstep {what} {v} exceeds u64: {err}"))
    })
}

/// Per-step weight bytes of the model, independent of routing.
struct ModelWeightTraffic {
    /// Non-routed bytes of all decoder layers (norms, attention, dense MLP / router + shared expert).
    layers_non_routed: u64,
    /// `lm_head` projection bytes.
    lm_head: u64,
    /// Bytes of one routed expert bundle.
    expert_bundle: u64,
    /// Routed expert bytes of one token with full top-$k$ routing in every `MoE` layer.
    full_top_k_routed: u64,
}

impl ModelWeightTraffic {
    fn of(model: &Model) -> flm_common::Result<Self> {
        let layers_non_routed = model
            .layers
            .iter()
            .map(|layer| usize_to_u64(layer.non_routed_weight_bytes(), "layer weight bytes"))
            .try_fold(0_u64, |acc, bytes| bytes.map(|b| acc.saturating_add(b)))?;
        let expert_bundle = usize_to_u64(model.expert_bundle_bytes(), "expert bundle bytes")?;
        let top_k_sum = model
            .layers
            .iter()
            .filter_map(|layer| match &layer.mlp {
                flm_model::MlpModule::Moe(moe) if layer.is_active() => Some(moe.top_k),
                flm_model::MlpModule::Moe(_) | flm_model::MlpModule::Dense(_) => None,
            })
            .try_fold(0_u64, |acc, k| {
                usize_to_u64(k, "top_k").map(|k| acc.saturating_add(k))
            })?;
        Ok(Self {
            layers_non_routed,
            lm_head: usize_to_u64(model.lm_head.resident_weight_bytes(), "lm_head bytes")?,
            expert_bundle,
            full_top_k_routed: top_k_sum.saturating_mul(expert_bundle),
        })
    }
}

/// Account the weight traffic of a finished lockstep step.
///
/// # Errors
/// Returns [`flm_common::Error::InvalidShape`] if a byte count overflows or the step read no
/// weights at all (a model without projection weights cannot be accounted honestly).
pub(super) fn account_lockstep_weight_traffic(
    model: &Model,
    slots: &[HeterogeneousBranchSlot<'_>],
    execution: LockstepExecution,
    pos_offsets: Vec<u32>,
) -> flm_common::Result<LockstepDecodeMetrics> {
    let active_m = slots.len();
    let num_layers = model.layers.len();
    let traffic = ModelWeightTraffic::of(model)?;

    let mut unique_routed_experts_per_layer = Vec::with_capacity(num_layers);
    let mut naive_routed_expert_slots_per_layer = Vec::with_capacity(num_layers);
    let mut layer_experts: Vec<u32> =
        Vec::with_capacity(active_m.saturating_mul(model.config.num_experts_per_tok.max(1)));
    for layer_idx in 0..num_layers {
        layer_experts.clear();
        for slot in slots {
            extend_routed_experts_for_session_layer(
                model,
                slot.state,
                layer_idx,
                &mut layer_experts,
            );
        }
        naive_routed_expert_slots_per_layer.push(layer_experts.len());
        layer_experts.sort_unstable();
        layer_experts.dedup();
        unique_routed_experts_per_layer.push(layer_experts.len());
    }

    let routed_selections = if execution.deduplicates_routed_experts() {
        unique_routed_experts_per_layer
            .iter()
            .try_fold(0_u64, |acc, &n| {
                usize_to_u64(n, "unique routed selections").map(|n| acc.saturating_add(n))
            })?
    } else {
        naive_routed_expert_slots_per_layer
            .iter()
            .try_fold(0_u64, |acc, &n| {
                usize_to_u64(n, "routed selections").map(|n| acc.saturating_add(n))
            })?
    };
    let naive_routed_selections = naive_routed_expert_slots_per_layer
        .iter()
        .try_fold(0_u64, |acc, &n| {
            usize_to_u64(n, "naive routed selections").map(|n| acc.saturating_add(n))
        })?;
    let routed_bytes = routed_selections.saturating_mul(traffic.expert_bundle);
    let naive_routed_bytes = naive_routed_selections.saturating_mul(traffic.expert_bundle);
    let m = usize_to_u64(active_m, "branch count")?;
    let dense_reads = execution.dense_weight_reads_per_layer(active_m);
    let lm_head_weight_reads = execution.lm_head_weight_reads(active_m);
    let lm_head_bytes_read =
        usize_to_u64(lm_head_weight_reads, "lm_head reads")?.saturating_mul(traffic.lm_head);
    let layers_bytes_read =
        usize_to_u64(dense_reads, "dense layer reads")?.saturating_mul(traffic.layers_non_routed);

    let total_weight_bytes_read = layers_bytes_read
        .saturating_add(lm_head_bytes_read)
        .saturating_add(routed_bytes);
    let separate_m1_total_weight_bytes = m
        .saturating_mul(traffic.layers_non_routed.saturating_add(traffic.lm_head))
        .saturating_add(naive_routed_bytes);
    if total_weight_bytes_read == 0 {
        return Err(flm_common::Error::InvalidShape(
            "lockstep decode read zero weight bytes; the model has no projection weights"
                .to_owned(),
        ));
    }
    let throughput_speedup_factor =
        u64_to_f64(separate_m1_total_weight_bytes) / u64_to_f64(total_weight_bytes_read);

    let seq_lens = pos_offsets.clone();
    Ok(LockstepDecodeMetrics {
        active_branches_m: active_m,
        pos_offsets,
        seq_lens,
        execution,
        dense_weight_reads_per_layer: dense_reads,
        lm_head_weight_reads,
        unique_routed_experts_per_layer,
        naive_routed_expert_slots_per_layer,
        total_weight_bytes_read,
        single_branch_weight_bytes: traffic
            .layers_non_routed
            .saturating_add(traffic.lm_head)
            .saturating_add(traffic.full_top_k_routed),
        separate_m1_total_weight_bytes,
        throughput_speedup_factor,
    })
}

#[cfg(test)]
mod tests {
    use super::{HIGH_WORD_SCALE, LockstepExecution, u64_to_f64};

    /// A byte count above `u32::MAX` (the bound that used to overflow) with non-zero low bits.
    const ABOVE_U32_BYTES: u64 = 5 * (1_u64 << 32) + 1_327_104;

    #[test]
    fn u64_to_f64_handles_counts_above_u32() {
        let expected = 5.0_f64.mul_add(HIGH_WORD_SCALE, 1_327_104.0);
        assert!((u64_to_f64(ABOVE_U32_BYTES) - expected).abs() < f64::EPSILON * expected);
    }

    #[test]
    fn lm_head_reads_follow_execution_path() {
        const BRANCHES: usize = 3;
        assert_eq!(
            LockstepExecution::SharedEmbeddingAndHead.lm_head_weight_reads(BRANCHES),
            1
        );
        assert_eq!(
            LockstepExecution::PerBranchDecode.lm_head_weight_reads(BRANCHES),
            BRANCHES
        );
    }
}

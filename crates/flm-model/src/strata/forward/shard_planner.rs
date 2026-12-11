//! Exact min-max bottleneck dynamic programming cluster planner for `qwen4exp` / Strata sharding.
//!
//! Solves contiguous `[start_layer..end_layer)` assignments across `1..=64` heterogeneous phones in
//! `O(N * L^2)` time, minimizing `max_i ((weights_i + state_i) / budget_i)` (with minimum sum of
//! squared load ratios as deterministic tie-breaker) while strictly enforcing
//! `weights_i + state_i <= budget_i` on every node.

use std::{cmp::Ordering, ops::Range};

use flm_common::{Error, Result};

use super::{
    super::num::copy_at,
    StrataModel,
    shard::{WIRE_HEADER_BYTES, q8_0_encoded_bytes},
};

/// Maximum number of pipeline phones supported by [`StrataModel::solve_phone_cluster_plan_with_context`].
pub const MAX_STRATA_CLUSTER_PHONES: usize = 64;

const F32_BYTES: u64 = 4;
const F16_BYTES: u64 = 2;
const KV_PAIR_FACTOR: u64 = 2;
const INDEXER_SPARE_POOLED_ROWS: u64 = 2;
const BF16_WIRE_ELEM_BYTES: usize = 2;
const F32_WIRE_ELEM_BYTES: usize = 4;
const RATIO_PPM_SCALE: u128 = 1_000_000;

/// Assignment for a single phone / worker node in a GPU-resident `Strata` cluster pipeline.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StrataPhoneShardAssignment {
    /// Zero-based phone index in the ring (`0` = head node, `last` = tail node).
    pub node_index: usize,
    /// Contiguous `[start_layer..end_layer)` assigned to this phone.
    pub layers: Range<usize>,
    /// Total resident weight bytes (trunk + `latent_dense` + all `512` experts + head/tail projections).
    pub resident_weight_bytes: u64,
    /// Per-session persistent state bytes (`GDN` + `QSA` KV/indexer + `PLE` history) on this phone.
    pub state_bytes: u64,
    /// Single-token inter-phone wire frame size in bytes using `q8_0` quantization.
    pub q8_0_wire_bytes_per_hop: usize,
    /// Usable GPU/UMA budget configured for this phone.
    pub budget_bytes: u64,
}

/// Complete multi-phone GPU-resident sharding plan for a `qwen4exp` / Strata model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StrataPhoneClusterPlan {
    /// Ordered shard assignments tiling `0..n_layers`.
    pub shards: Vec<StrataPhoneShardAssignment>,
    /// Wire payload size in bytes per inter-phone hop using `q8_0` activation framing.
    pub q8_0_wire_bytes_per_hop: usize,
    /// Wire payload size in bytes per inter-phone hop using `bf16` activation framing.
    pub bf16_wire_bytes_per_hop: usize,
    /// Wire payload size in bytes per inter-phone hop using lossless `f32` activation framing.
    pub f32_wire_bytes_per_hop: usize,
    /// Single 3-gram PLE row read size (`B/token`) fetched once from flash on the head phone (`0` if no PLE).
    pub head_ple_flash_read_bytes_per_token: usize,
}

/// Exact non-negative rational `used / budget` compared with overflow-free 128-bit cross products.
#[derive(Debug, Clone, Copy, Eq)]
struct LoadRatio {
    used: u64,
    budget: u64,
}

impl LoadRatio {
    const ZERO: Self = Self { used: 0, budget: 1 };

    fn squared_ppm(self) -> u128 {
        let ppm = u128::from(self.used)
            .saturating_mul(RATIO_PPM_SCALE)
            .div_euclid(u128::from(self.budget.max(1)));
        ppm.saturating_mul(ppm)
    }
}

impl PartialEq for LoadRatio {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl PartialOrd for LoadRatio {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for LoadRatio {
    fn cmp(&self, other: &Self) -> Ordering {
        let lhs = u128::from(self.used).saturating_mul(u128::from(other.budget));
        let rhs = u128::from(other.used).saturating_mul(u128::from(self.budget));
        lhs.cmp(&rhs)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct DpCost {
    bottleneck: LoadRatio,
    sum_sq_ppm: u128,
}

/// Pre-extracted per-layer weight and state cost inputs for the exact min-max shard DP.
#[derive(Debug, Clone)]
pub(crate) struct StrataClusterCostModel {
    pub(crate) layer_weight_bytes: Vec<u64>,
    pub(crate) layer_state_bytes: Vec<u64>,
    pub(crate) is_ple_layer: Vec<bool>,
    pub(crate) ple_shared_state_bytes: u64,
    pub(crate) head_fixed_weight_bytes: u64,
    pub(crate) tail_fixed_weight_bytes: u64,
    pub(crate) hc_dim: usize,
    pub(crate) ple_dim: usize,
    pub(crate) head_ple_flash_read_bytes_per_token: usize,
}

struct PrefixCosts {
    weight: Vec<u64>,
    state: Vec<u64>,
    ple_count: Vec<usize>,
    ple_shared_state_bytes: u64,
    head_fixed: u64,
    tail_fixed: u64,
    n_nodes: usize,
}

impl PrefixCosts {
    fn build(model: &StrataClusterCostModel, n_nodes: usize) -> Self {
        let n_layers = model.layer_weight_bytes.len();
        let mut weight: Vec<u64> = Vec::with_capacity(n_layers + 1);
        let mut state: Vec<u64> = Vec::with_capacity(n_layers + 1);
        let mut ple_count: Vec<usize> = Vec::with_capacity(n_layers + 1);
        let mut acc_w = 0u64;
        let mut acc_s = 0u64;
        let mut acc_ple = 0usize;
        weight.push(acc_w);
        state.push(acc_s);
        ple_count.push(acc_ple);

        for l in 0..n_layers {
            acc_w = acc_w.saturating_add(copy_at(&model.layer_weight_bytes, l, 0));
            acc_s = acc_s.saturating_add(copy_at(&model.layer_state_bytes, l, 0));
            acc_ple += usize::from(model.is_ple_layer.get(l) == Some(&true));
            weight.push(acc_w);
            state.push(acc_s);
            ple_count.push(acc_ple);
        }

        Self {
            weight,
            state,
            ple_count,
            ple_shared_state_bytes: model.ple_shared_state_bytes,
            head_fixed: model.head_fixed_weight_bytes,
            tail_fixed: model.tail_fixed_weight_bytes,
            n_nodes,
        }
    }

    fn span_costs(&self, node_idx: usize, start: usize, end: usize) -> (u64, u64, u64) {
        let mut fixed = if node_idx == 0 { self.head_fixed } else { 0 };
        if node_idx + 1 == self.n_nodes {
            fixed = fixed.saturating_add(self.tail_fixed);
        }
        let layer_w = copy_at(&self.weight, end, 0).saturating_sub(copy_at(&self.weight, start, 0));
        let weights = fixed.saturating_add(layer_w);

        let base_state =
            copy_at(&self.state, end, 0).saturating_sub(copy_at(&self.state, start, 0));
        let ple_state = if copy_at(&self.ple_count, end, 0) > copy_at(&self.ple_count, start, 0) {
            self.ple_shared_state_bytes
        } else {
            0
        };
        let state_bytes = base_state.saturating_add(ple_state);
        let total = weights.saturating_add(state_bytes);
        (weights, state_bytes, total)
    }
}

fn validate_cluster_budgets(n_layers: usize, budgets: &[u64]) -> Result<()> {
    if n_layers == 0 {
        return Err(Error::Config(
            "cannot solve Strata phone cluster plan for 0-layer model".to_owned(),
        ));
    }
    if budgets.is_empty() {
        return Err(Error::Config(
            "solve_phone_resident_shard_plan requires at least one phone budget".to_owned(),
        ));
    }
    if budgets.len() > MAX_STRATA_CLUSTER_PHONES {
        return Err(Error::Config(format!(
            "phone count {} exceeds maximum supported cluster size {MAX_STRATA_CLUSTER_PHONES}",
            budgets.len()
        )));
    }
    if budgets.len() > n_layers {
        return Err(Error::Config(format!(
            "phone count {} exceeds model layer count {n_layers}",
            budgets.len()
        )));
    }
    for (idx, &budget) in budgets.iter().enumerate() {
        if budget == 0 {
            return Err(Error::Config(format!(
                "phone {idx} GPU/UMA budget must be non-zero"
            )));
        }
    }
    Ok(())
}

pub(crate) fn solve_min_max_cluster_plan(
    model: &StrataClusterCostModel,
    phone_gpu_budgets_bytes: &[u64],
) -> Result<StrataPhoneClusterPlan> {
    let n_layers = model.layer_weight_bytes.len();
    validate_cluster_budgets(n_layers, phone_gpu_budgets_bytes)?;

    let n_nodes = phone_gpu_budgets_bytes.len();
    let prefix = PrefixCosts::build(model, n_nodes);
    let stride = n_layers + 1;
    let mut dp: Vec<Option<DpCost>> = vec![None; (n_nodes + 1) * stride];
    let mut parent: Vec<usize> = vec![0; (n_nodes + 1) * stride];
    if let Some(origin) = dp.first_mut() {
        *origin = Some(DpCost {
            bottleneck: LoadRatio::ZERO,
            sum_sq_ppm: 0,
        });
    }

    for (node_idx, &budget) in phone_gpu_budgets_bytes.iter().enumerate() {
        let min_start = node_idx;
        let max_start = n_layers - (n_nodes - node_idx);
        let max_end = n_layers - (n_nodes - 1 - node_idx);
        let cur_row = node_idx * stride;
        let next_row = (node_idx + 1) * stride;

        for start in min_start..=max_start {
            let Some(prev_cost) = dp.get(cur_row + start).copied().flatten() else {
                continue;
            };
            let min_end = if node_idx + 1 == n_nodes {
                n_layers
            } else {
                start + 1
            };
            for end in min_end..=max_end {
                let (_weights, _state, total_used) = prefix.span_costs(node_idx, start, end);
                if total_used > budget {
                    break;
                }
                let node_ratio = LoadRatio {
                    used: total_used,
                    budget,
                };
                let candidate = DpCost {
                    bottleneck: prev_cost.bottleneck.max(node_ratio),
                    sum_sq_ppm: prev_cost
                        .sum_sq_ppm
                        .saturating_add(node_ratio.squared_ppm()),
                };
                if let Some(slot) = dp.get_mut(next_row + end)
                    && slot.is_none_or(|existing| candidate < existing)
                {
                    *slot = Some(candidate);
                    if let Some(par) = parent.get_mut(next_row + end) {
                        *par = start;
                    }
                }
            }
        }
    }

    if dp
        .get(n_nodes * stride + n_layers)
        .copied()
        .flatten()
        .is_none()
    {
        let total_required = prefix
            .head_fixed
            .saturating_add(prefix.tail_fixed)
            .saturating_add(copy_at(&prefix.weight, n_layers, 0))
            .saturating_add(copy_at(&prefix.state, n_layers, 0))
            .saturating_add(if copy_at(&prefix.ple_count, n_layers, 0) > 0 {
                prefix.ple_shared_state_bytes
            } else {
                0
            });
        let total_budget = phone_gpu_budgets_bytes
            .iter()
            .fold(0u64, |acc, &b| acc.saturating_add(b));
        return Err(Error::Config(format!(
            "no feasible {n_nodes}-phone shard assignment for {n_layers} layers: cluster needs >= {total_required} B across heterogeneous budgets totaling {total_budget} B"
        )));
    }

    let q8_0_wire_bytes_per_hop =
        WIRE_HEADER_BYTES + q8_0_encoded_bytes(model.hc_dim) + q8_0_encoded_bytes(model.ple_dim);
    let total_elems = model.hc_dim.saturating_add(model.ple_dim);

    let mut boundaries = vec![0usize; n_nodes + 1];
    if let Some(last) = boundaries.get_mut(n_nodes) {
        *last = n_layers;
    }
    for node_idx in (0..n_nodes).rev() {
        let end = copy_at(&boundaries, node_idx + 1, n_layers);
        let prev = copy_at(&parent, (node_idx + 1) * stride + end, 0);
        if let Some(slot) = boundaries.get_mut(node_idx) {
            *slot = prev;
        }
    }

    let mut shards = Vec::with_capacity(n_nodes);
    for (node_idx, &budget_bytes) in phone_gpu_budgets_bytes.iter().enumerate() {
        let start = copy_at(&boundaries, node_idx, 0);
        let end = copy_at(&boundaries, node_idx + 1, start);
        let (resident_weight_bytes, state_bytes, _total) = prefix.span_costs(node_idx, start, end);
        shards.push(StrataPhoneShardAssignment {
            node_index: node_idx,
            layers: start..end,
            resident_weight_bytes,
            state_bytes,
            q8_0_wire_bytes_per_hop,
            budget_bytes,
        });
    }

    Ok(StrataPhoneClusterPlan {
        shards,
        q8_0_wire_bytes_per_hop,
        bf16_wire_bytes_per_hop: WIRE_HEADER_BYTES + total_elems * BF16_WIRE_ELEM_BYTES,
        f32_wire_bytes_per_hop: WIRE_HEADER_BYTES + total_elems * F32_WIRE_ELEM_BYTES,
        head_ple_flash_read_bytes_per_token: model.head_ple_flash_read_bytes_per_token,
    })
}

const fn single_gdn_layer_state_bytes(geom: &super::super::config::StrataGeometry) -> u64 {
    let s = geom.ssm_state_size as u64;
    let hv = geom.ssm_v_heads as u64;
    let rec = s.saturating_mul(hv).saturating_mul(s);
    let conv_hist = geom.ssm_d_conv.saturating_sub(1) as u64;
    let conv = (geom.ssm_conv_channels as u64).saturating_mul(conv_hist);
    rec.saturating_add(conv).saturating_mul(F32_BYTES)
}

fn single_qsa_layer_state_bytes(
    geom: &super::super::config::StrataGeometry,
    context_len: usize,
) -> u64 {
    if context_len == 0 {
        return 0;
    }
    let ctx = context_len as u64;
    let kv_bytes = ctx
        .saturating_mul(geom.n_head_kv as u64)
        .saturating_mul(geom.head_dim as u64)
        .saturating_mul(KV_PAIR_FACTOR)
        .saturating_mul(F16_BYTES);
    let block = (geom.idx_block.max(1)) as u64;
    let pooled_rows = ctx
        .div_euclid(block)
        .saturating_add(INDEXER_SPARE_POOLED_ROWS);
    let idx_bytes = pooled_rows
        .saturating_add(block)
        .saturating_mul(geom.idx_key_dim as u64)
        .saturating_mul(F32_BYTES);
    kv_bytes.saturating_add(idx_bytes)
}

const fn ple_history_state_bytes(geom: &super::super::config::StrataGeometry) -> u64 {
    if geom.ple.layers.is_empty() {
        return 0;
    }
    (geom.ple.hist_rows as u64)
        .saturating_mul(geom.hc_count as u64)
        .saturating_mul(geom.n_embd as u64)
        .saturating_mul(F32_BYTES)
}

impl StrataModel {
    fn build_cluster_cost_model(&self, context_len: usize) -> StrataClusterCostModel {
        let n_layers = self.geom.n_layers;
        let du_per_layer = (self.du_spec.layer_d_bytes + self.du_spec.layer_u_bytes) as u64;
        let gdn_state = if context_len == 0 {
            0
        } else {
            single_gdn_layer_state_bytes(&self.geom)
        };
        let qsa_state = single_qsa_layer_state_bytes(&self.geom, context_len);
        let ple_shared_state_bytes = if context_len == 0 {
            0
        } else {
            ple_history_state_bytes(&self.geom)
        };

        let mut layer_weight_bytes = Vec::with_capacity(n_layers);
        let mut layer_state_bytes = Vec::with_capacity(n_layers);
        let mut is_ple_layer = vec![false; n_layers];
        for &ple_l in &self.geom.ple.layers {
            if let Some(slot) = is_ple_layer.get_mut(ple_l) {
                *slot = true;
            }
        }

        for l in 0..n_layers {
            let skel_l = self
                .layout
                .layers
                .get(l)
                .map_or(0, |ly| ly.packed_bytes as u64);
            let exp_l = self.experts.layers.get(l).map_or(0, |ex| {
                (ex.blob_bytes as u64).saturating_mul(self.geom.n_expert as u64)
            });
            layer_weight_bytes.push(skel_l.saturating_add(du_per_layer).saturating_add(exp_l));

            let is_gdn = self.geom.recurrent_layers.get(l) == Some(&true);
            layer_state_bytes.push(if is_gdn { gdn_state } else { qsa_state });
        }

        let ple_dim = if self.geom.ple.layers.is_empty() {
            0
        } else {
            self.geom.n_embd
        };
        let head_ple_flash_read_bytes_per_token = self.ple_reader.as_ref().map_or(0, |reader| {
            reader.meta().row_bytes * self.geom.ple.total_heads
        });

        StrataClusterCostModel {
            layer_weight_bytes,
            layer_state_bytes,
            is_ple_layer,
            ple_shared_state_bytes,
            head_fixed_weight_bytes: self.layout.token_embd.byte_len as u64,
            tail_fixed_weight_bytes: (self.layout.output_hc_bytes
                + self.layout.output_weight.byte_len) as u64,
            hc_dim: self.geom.hc_dim(),
            ple_dim,
            head_ple_flash_read_bytes_per_token,
        }
    }

    /// Solve an exact min-max bottleneck GPU/UMA-resident contiguous layer split across `1..=64`
    /// heterogeneous `phone_gpu_budgets_bytes` accounting for weights, fixed head/tail endpoints,
    /// and per-layer `GDN`/`QSA`/`PLE` session state at `context_len`.
    ///
    /// Minimizes `max_i ((resident_weight_bytes_i + state_bytes_i) / budget_bytes_i)` in
    /// `O(N * L^2)` time while strictly enforcing
    /// `resident_weight_bytes_i + state_bytes_i <= budget_bytes_i` on every phone.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if `phone_gpu_budgets_bytes` is empty, exceeds `64` or `n_layers`,
    /// contains a zero budget, or has no feasible assignment covering all `n_layers`.
    pub fn solve_phone_cluster_plan_with_context(
        &self,
        phone_gpu_budgets_bytes: &[u64],
        context_len: usize,
    ) -> Result<StrataPhoneClusterPlan> {
        let cost_model = self.build_cluster_cost_model(context_len);
        solve_min_max_cluster_plan(&cost_model, phone_gpu_budgets_bytes)
    }

    /// Solve an exact min-max bottleneck GPU/UMA-resident contiguous layer split across
    /// `phone_gpu_budgets_bytes` at this model's fitted `context_len`.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if `phone_gpu_budgets_bytes` is invalid or cannot fit all layers.
    pub fn solve_phone_resident_shard_plan(
        &self,
        phone_gpu_budgets_bytes: &[u64],
    ) -> Result<StrataPhoneClusterPlan> {
        self.solve_phone_cluster_plan_with_context(
            phone_gpu_budgets_bytes,
            self.fit_plan.context_len,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::strata::{
        StrataExpertFormat, SyntheticStrataOptions, build_synthetic_strata_byte_sources,
        forward::{
            StrataModelOpenOptions, StrataShardActivationPacket, StrataShardBatchPacket,
            WIRE_DTYPE_Q8_0,
        },
        gpu_accel::StrataGpuPolicy,
    };

    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * MIB;

    fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
        let mut dot = 0.0_f64;
        let mut na = 0.0_f64;
        let mut nb = 0.0_f64;
        for (&va, &vb) in a.iter().zip(b.iter()) {
            let fa = f64::from(va);
            let fb = f64::from(vb);
            dot += fa * fb;
            na += fa * fa;
            nb += fb * fb;
        }
        let denom = (na * nb).sqrt();
        if denom > 0.0 { dot / denom } else { 1.0 }
    }

    fn u64_to_f64_lossless(val: u64) -> f64 {
        const U32_MODULUS_F64: f64 = 4_294_967_296.0;
        let [b0, b1, b2, b3, b4, b5, b6, b7] = val.to_le_bytes();
        let low = u32::from_le_bytes([b0, b1, b2, b3]);
        let high = u32::from_le_bytes([b4, b5, b6, b7]);
        f64::from(high).mul_add(U32_MODULUS_F64, f64::from(low))
    }

    /// Build a realistic 48-layer `Qwen Flash 145B` (`hc_dim = 10240`, `ple_dim = 2560`, 36 GDN + 12 QSA)
    /// per-layer cost model at `context_len`.
    fn make_qwen_flash_145b_48l_cost_model(context_len: usize) -> StrataClusterCostModel {
        const N_LAYERS: usize = 48;
        const HC_DIM: usize = 10_240;
        const PLE_DIM: usize = 2_560;
        let gdn_layer_weight = 960 * MIB;
        let qsa_layer_weight = 1_010 * MIB;
        let gdn_state = 3_268_608_u64; // (128*48*128 + 10240*3) * 4 B
        let ctx = context_len as u64;
        let qsa_state = if ctx == 0 {
            0
        } else {
            ctx * 2 * 256 * 2 * 2 + (ctx.div_euclid(4) + 6) * 128 * 4
        };

        let mut layer_weight_bytes = Vec::with_capacity(N_LAYERS);
        let mut layer_state_bytes = Vec::with_capacity(N_LAYERS);
        let mut is_ple_layer = vec![false; N_LAYERS];
        is_ple_layer[1] = true;
        for l in 0..N_LAYERS {
            let is_qsa = l % 4 == 3;
            layer_weight_bytes.push(if is_qsa {
                qsa_layer_weight
            } else {
                gdn_layer_weight
            });
            layer_state_bytes.push(if is_qsa { qsa_state } else { gdn_state });
        }

        StrataClusterCostModel {
            layer_weight_bytes,
            layer_state_bytes,
            is_ple_layer,
            ple_shared_state_bytes: 9 * 10_240 * 4,
            head_fixed_weight_bytes: 340 * MIB,
            tail_fixed_weight_bytes: 380 * MIB,
            hc_dim: HC_DIM,
            ple_dim: PLE_DIM,
            head_ple_flash_read_bytes_per_token: 2_560,
        }
    }

    #[test]
    fn test_q8_0_wire_framing_145b_compression_and_edge_cases() -> Result<()> {
        // Full 145B shape: hc_dim = 10240, ple_dim = 2560 (12,800 f32s = 51,200 B raw).
        let residual_hc: Vec<f32> = (0..10_240_u16)
            .map(|i| (f32::from(i) * 0.013).sin() * 3.5)
            .collect();
        let ple_emb: Vec<f32> = (0..2_560_u16)
            .map(|i| (f32::from(i) * 0.029).cos() * 0.4)
            .collect();
        let pkt = StrataShardActivationPacket {
            pos: 42,
            residual_hc: residual_hc.clone(),
            ple_emb: ple_emb.clone(),
        };

        let f32_wire = pkt.encode_wire_f32()?;
        let bf16_wire = pkt.encode_wire_bf16()?;
        let q8_wire = pkt.encode_wire_q8_0()?;

        assert_eq!(q8_wire[4], WIRE_DTYPE_Q8_0);
        assert_eq!(f32_wire.len(), 20 + 12_800 * 4); // 51,220 B
        assert_eq!(bf16_wire.len(), 20 + 12_800 * 2); // 25,620 B
        assert_eq!(q8_wire.len(), 20 + 12_800_usize.div_euclid(32) * 34); // 13,620 B (~13.3 KiB)
        assert!(q8_wire.len() < bf16_wire.len());
        assert!(q8_wire.len() * 3 < f32_wire.len());

        let decoded = StrataShardActivationPacket::decode_wire(&q8_wire)?;
        assert_eq!(decoded.pos, 42);
        assert_eq!(decoded.residual_hc.len(), 10_240);
        assert_eq!(decoded.ple_emb.len(), 2_560);
        assert!(cosine_similarity(&residual_hc, &decoded.residual_hc) > 0.9999);
        assert!(cosine_similarity(&ple_emb, &decoded.ple_emb) > 0.9999);

        // Non-multiple-of-32 + all-zero PLE roundtrip.
        let odd_pkt = StrataShardActivationPacket {
            pos: 7,
            residual_hc: (0..50_u16).map(|i| f32::from(i) - 25.0).collect(),
            ple_emb: vec![0.0; 13],
        };
        let odd_dec = StrataShardActivationPacket::decode_wire(&odd_pkt.encode_wire_q8_0()?)?;
        assert_eq!(odd_dec.pos, 7);
        assert_eq!(odd_dec.residual_hc.len(), 50);
        assert_eq!(odd_dec.ple_emb, vec![0.0; 13]);

        // Non-finite activation & truncated frame rejected loudly.
        let nan_pkt = StrataShardActivationPacket {
            pos: 0,
            residual_hc: vec![f32::NAN; 32],
            ple_emb: Vec::new(),
        };
        assert!(nan_pkt.encode_wire_q8_0().is_err());
        assert!(StrataShardActivationPacket::decode_wire(&q8_wire[..q8_wire.len() - 1]).is_err());
        Ok(())
    }

    #[test]
    fn test_20_phone_heterogeneous_min_max_dp_balances_layers_and_respects_context() -> Result<()> {
        // 20 phones with homogeneous 6 GiB budgets: naive greedy would pack 6 layers onto phones
        // 0..7 and fail/starve phones 8..19; exact min-max DP assigns 2..=3 layers to EVERY phone!
        let model_8k = make_qwen_flash_145b_48l_cost_model(8_192);
        let twenty_uniform = vec![6 * GIB; 20];
        let uniform_plan = solve_min_max_cluster_plan(&model_8k, &twenty_uniform)?;
        assert_eq!(uniform_plan.shards.len(), 20);
        assert_eq!(uniform_plan.q8_0_wire_bytes_per_hop, 13_620);
        assert_eq!(uniform_plan.shards.first().map(|s| s.layers.start), Some(0));
        assert_eq!(uniform_plan.shards.last().map(|s| s.layers.end), Some(48));

        let mut prev_end = 0usize;
        let mut total_w = 0u64;
        let mut total_s = 0u64;
        for shard in &uniform_plan.shards {
            assert_eq!(shard.layers.start, prev_end);
            let span = shard.layers.len();
            assert!(
                (2..=3).contains(&span),
                "phone {} got unbalanced {} layers ({:?}); expected 2..=3 across 20 phones",
                shard.node_index,
                span,
                shard.layers
            );
            assert!(
                shard.resident_weight_bytes + shard.state_bytes <= shard.budget_bytes,
                "phone {} exceeded budget",
                shard.node_index
            );
            assert!(shard.state_bytes > 0);
            assert_eq!(shard.q8_0_wire_bytes_per_hop, 13_620);
            prev_end = shard.layers.end;
            total_w += shard.resident_weight_bytes;
            total_s += shard.state_bytes;
        }
        let expected_w: u64 = model_8k.head_fixed_weight_bytes
            + model_8k.tail_fixed_weight_bytes
            + model_8k.layer_weight_bytes.iter().sum::<u64>();
        let expected_s: u64 =
            model_8k.ple_shared_state_bytes + model_8k.layer_state_bytes.iter().sum::<u64>();
        assert_eq!(total_w, expected_w);
        assert_eq!(total_s, expected_s);

        // 20 heterogeneous phones (mix of 2.6 GiB tight phones, 4.2 GiB mid phones, and 6.5 GiB
        // flagship phones) at 65,536-token context where QSA KV cache is ~136 MiB/layer:
        let model_64k = make_qwen_flash_145b_48l_cost_model(65_536);
        let mut hetero_budgets = Vec::with_capacity(20);
        for idx in 0..20usize {
            let budget_mib = match idx % 4 {
                0 => 4_400,
                1 => 2_500, // can fit at most 2 layers!
                2 => 3_500,
                _ => 5_500,
            };
            hetero_budgets.push(budget_mib * MIB);
        }
        let hetero_plan = solve_min_max_cluster_plan(&model_64k, &hetero_budgets)?;
        assert_eq!(hetero_plan.shards.len(), 20);
        let mut max_util = 0.0_f64;
        for shard in &hetero_plan.shards {
            let used = shard.resident_weight_bytes + shard.state_bytes;
            assert!(
                used <= shard.budget_bytes,
                "phone {} used {} > budget {}",
                shard.node_index,
                used,
                shard.budget_bytes
            );
            if shard.node_index % 4 == 1 {
                assert!(shard.layers.len() <= 2);
            }
            max_util =
                max_util.max(u64_to_f64_lossless(used) / u64_to_f64_lossless(shard.budget_bytes));
        }
        assert!(
            max_util < 0.85,
            "min-max DP must keep heterogeneous 20-phone bottleneck < 85%, got {max_util:.3}"
        );

        // 64-phone max cluster scale-out succeeds on a 64-layer cost model; 65 phones rejected.
        let sixty_four_layer_model = StrataClusterCostModel {
            layer_weight_bytes: vec![512 * MIB; 64],
            layer_state_bytes: vec![16 * MIB; 64],
            is_ple_layer: vec![false; 64],
            ple_shared_state_bytes: 0,
            head_fixed_weight_bytes: 128 * MIB,
            tail_fixed_weight_bytes: 128 * MIB,
            hc_dim: 10_240,
            ple_dim: 0,
            head_ple_flash_read_bytes_per_token: 0,
        };
        let plan_64 = solve_min_max_cluster_plan(&sixty_four_layer_model, &vec![2 * GIB; 64])?;
        assert_eq!(plan_64.shards.len(), 64);
        assert!(plan_64.shards.iter().all(|s| s.layers.len() == 1));
        assert!(solve_min_max_cluster_plan(&sixty_four_layer_model, &vec![2 * GIB; 65]).is_err());
        assert!(solve_min_max_cluster_plan(&model_8k, &[]).is_err());
        assert!(solve_min_max_cluster_plan(&model_8k, &[0, 8 * GIB]).is_err());
        assert!(solve_min_max_cluster_plan(&model_8k, &[GIB; 20]).is_err());
        Ok(())
    }

    #[test]
    fn test_strata_batched_prefill_spec_verify_and_q8_0_multi_phone_parity() -> Result<()> {
        let sources = build_synthetic_strata_byte_sources(SyntheticStrataOptions {
            expert_format: StrataExpertFormat::Q3kIq4Nl,
            seed: 2026,
            nvfp4_ple: false,
        })?;
        let mut profile = flm_common::policy::DeviceProfile::default();
        profile.memory.total_ram_bytes = 2 * GIB;
        profile.memory.available_budget_bytes = GIB;
        let model = StrataModel::from_byte_sources(
            sources,
            StrataModelOpenOptions {
                device_profile: profile.clone(),
                gpu_policy: StrataGpuPolicy::Disabled,
                requested_context_len: 128,
                ..StrataModelOpenOptions::default()
            },
        )?;

        let n_layers = model.geometry().n_layers;
        assert_eq!(n_layers, 4);
        let vocab = model.geometry().n_vocab;

        // Plan across all 4 phones with explicit context and verify q8_0 wire size matches exact frame.
        let plan = model.solve_phone_cluster_plan_with_context(&[64 * MIB; 4], 128)?;
        assert_eq!(plan.shards.len(), 4);
        for (idx, s) in plan.shards.iter().enumerate() {
            assert_eq!(s.layers, idx..(idx + 1));
            assert!(s.state_bytes > 0);
            assert!(s.resident_weight_bytes + s.state_bytes <= s.budget_bytes);
        }

        let prompt = [2u32, 5, 9, 13, 7, 11];
        let mut mono_state = model.new_session_state()?;
        let mut mono_prefill_logits = vec![0.0_f32; vocab];
        model.prefill_tokens(&mut mono_state, &prompt, &mut mono_prefill_logits, None)?;

        // Run multi-token batch prefill across 4 separate phone states with f32 wire frames.
        let mut phone_states: Vec<_> = (0..4)
            .map(|_idx| model.new_session_state())
            .collect::<Result<_>>()?;
        let batch0 = model.begin_shard_batch(&mut phone_states[0], &prompt, None)?;
        let f32_wire = batch0.encode_wire_f32()?;
        let bf16_wire = batch0.encode_wire_bf16()?;
        let q8_wire = batch0.encode_wire_q8_0()?;
        assert!(q8_wire.len() < bf16_wire.len());
        assert!(bf16_wire.len() < f32_wire.len());

        let mut cur_pkt = StrataShardBatchPacket::decode_wire(&f32_wire)?;
        for (idx, shard) in plan.shards.iter().enumerate() {
            model.forward_layer_range_batch(
                &mut phone_states[idx],
                shard.layers.clone(),
                &mut cur_pkt,
                None,
            )?;
            cur_pkt = StrataShardBatchPacket::decode_wire(&cur_pkt.encode_wire_f32()?)?;
        }
        let mut sharded_prefill_logits = vec![0.0_f32; vocab];
        model.finish_shard_batch_lm_head(
            &mut phone_states[3],
            &cur_pkt,
            &mut sharded_prefill_logits,
            None,
        )?;
        assert_eq!(
            mono_prefill_logits, sharded_prefill_logits,
            "multi-phone batched shard prefill must match monolithic prefill bit-for-bit"
        );

        // Speculative draft multi-token batch verification (`batch_tokens * vocab` logits) + q8_0 wire check.
        let draft = [4u32, 8, 12];
        let mut draft_pkt = model.begin_shard_batch(&mut phone_states[0], &draft, None)?;
        for (idx, shard) in plan.shards.iter().enumerate() {
            model.forward_layer_range_batch(
                &mut phone_states[idx],
                shard.layers.clone(),
                &mut draft_pkt,
                None,
            )?;
            let wire = draft_pkt.encode_wire_q8_0()?;
            draft_pkt = StrataShardBatchPacket::decode_wire(&wire)?;
        }
        let mut spec_all_logits = vec![0.0_f32; draft.len() * vocab];
        model.finish_shard_batch_lm_head(
            &mut phone_states[3],
            &draft_pkt,
            &mut spec_all_logits,
            None,
        )?;
        assert!(spec_all_logits.iter().all(|v| v.is_finite()));

        let mut mono_draft_last = vec![0.0_f32; vocab];
        for &tok in &draft {
            model.decode_token(&mut mono_state, tok, &mut mono_draft_last, None)?;
        }
        let q8_last = &spec_all_logits[(draft.len() - 1) * vocab..];
        let cos = cosine_similarity(&mono_draft_last, q8_last);
        assert!(
            cos > 0.98,
            "4-hop q8_0 speculative draft batch cosine similarity too low: {cos}"
        );

        // Verify exact single-token q8_0 wire size matches planner report.
        let single_pkt = model.begin_shard_step(&mut phone_states[0], 6, None)?;
        assert_eq!(
            single_pkt.encode_wire_q8_0()?.len(),
            plan.q8_0_wire_bytes_per_hop
        );

        // If the real 48-layer edge0-145b pack is present locally, verify 20-phone DP planning on it too!
        let real_145b =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/edge0-145b");
        if real_145b.join("model-skeleton.gguf").is_file() {
            profile.memory.total_ram_bytes = 64 * GIB;
            profile.memory.available_budget_bytes = 32 * GIB;
            let model_145b = StrataModel::open(
                &real_145b,
                StrataModelOpenOptions {
                    device_profile: profile,
                    residency_mode: flm_common::memory_budget::StrataResidencyMode::LowRamStream,
                    du_choice: flm_common::memory_budget::StrataDuChoice::Q4,
                    gpu_policy: StrataGpuPolicy::Disabled,
                    ..StrataModelOpenOptions::default()
                },
            )?;
            let twenty_phones = vec![6 * GIB; 20];
            let plan_20 =
                model_145b.solve_phone_cluster_plan_with_context(&twenty_phones, 16_384)?;
            assert_eq!(plan_20.shards.len(), 20);
            assert_eq!(plan_20.shards.last().map(|s| s.layers.end), Some(48));
            assert!(
                plan_20
                    .shards
                    .iter()
                    .all(|s| (2..=3).contains(&s.layers.len())
                        && s.resident_weight_bytes + s.state_bytes <= s.budget_bytes
                        && s.state_bytes > 0)
            );
            assert!(plan_20.q8_0_wire_bytes_per_hop * 3 < plan_20.f32_wire_bytes_per_hop);
        }
        Ok(())
    }
}

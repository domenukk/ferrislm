//! Per-layer expert co-activation trace recording and analysis (`Track L39.2`).

use std::{collections::BTreeMap, path::Path};

use flm_common::{Error, ExpertId, LayerIdx, Result, SlotId};
use flm_model::model::{AttentionModule, LayerState, MlpModule, Model, ModelState};
use flm_stream::ResidencyManager;
use serde::{Deserialize, Serialize};

/// A pair of routed experts (`e_i`, `e_j`) with `e_i < e_j` co-activated within the same token step (`L39.2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoActivatedPair {
    /// First expert index (`e_i`, where `e_i < e_j`).
    pub expert_a: usize,
    /// Second expert index (`e_j`, where `e_i < e_j`).
    pub expert_b: usize,
    /// Number of token steps where `e_i` and `e_j` were co-activated together (`C_l[e_i, e_j]`).
    pub count: u64,
    /// Whether `e_i` and `e_j` are contiguous in storage layout (`|e_i - e_j| == 1`).
    pub is_contiguous: bool,
}

/// Per-layer expert co-activation matrix summary (`L39.2`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayerCoActivationSummary {
    /// Zero-based transformer layer index (`l`).
    pub layer_idx: usize,
    /// Total number of routed experts in this layer (`E`).
    pub num_experts: usize,
    /// Top-`k` routing selection width (`k`).
    pub top_k: usize,
    /// Number of token steps recorded (`T`).
    pub total_tokens: usize,
    /// Total unordered co-activated pairs evaluated (`(k * (k - 1) / 2) * T`).
    pub total_pairs: u64,
    /// Number of co-activated pairs that are contiguous in storage (`|e_i - e_j| == 1`).
    pub contiguous_pairs: u64,
    /// Contiguous-pair adjacency rate (`contiguous_pairs / total_pairs`).
    pub contiguous_pair_adjacency_rate: f64,
    /// Top co-activated expert pairs sorted descending by count `C_l[e_i, e_j]`.
    pub top_coactivated_pairs: Vec<CoActivatedPair>,
}

/// Model-wide co-activation summary aggregated across all `MoE` layers (`L39.2`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CoActivationSummary {
    /// Number of `MoE` layers in the model (`L_moe`).
    pub moe_layers: usize,
    /// Top-`k` routing selection width (`k`).
    pub top_k: usize,
    /// Number of token steps recorded (`T`).
    pub recorded_tokens: usize,
    /// Total unordered pairs evaluated across all `MoE` layers.
    pub total_pairs_evaluated: u64,
    /// Total contiguous pairs (`|e_i - e_j| == 1`) across all `MoE` layers.
    pub total_contiguous_pairs: u64,
    /// Overall contiguous-pair adjacency rate across all `MoE` layers.
    pub mean_contiguous_pair_adjacency_rate: f64,
    /// Theoretical uniform random adjacency rate (`2 / E`).
    pub random_baseline_adjacency_rate: f64,
    /// Per-layer co-activation summaries.
    pub per_layer: Vec<LayerCoActivationSummary>,
}

/// Single-token routing record for one `MoE` layer (`L39.2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StepRoutingRecord {
    /// Zero-based decode token step (`t`).
    pub token_step: usize,
    /// Transformer layer index (`l`).
    pub layer_idx: usize,
    /// Set of `k` routed `ExpertId`s activated together.
    pub routed_experts: Vec<usize>,
}

/// Complete co-activation trace containing per-step routing and sparse `C_l[e_i, e_j]` matrices (`L39.2`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CoActivationTrace {
    /// Aggregated model-wide and per-layer co-activation summary.
    pub summary: CoActivationSummary,
    /// Per-step, per-layer routed expert top-`k` trace.
    pub per_step_routing: Vec<StepRoutingRecord>,
    /// Sparse non-zero pairwise co-activation counts `C_l[e_i, e_j]` per layer `l`.
    pub pairwise_counts: BTreeMap<usize, Vec<CoActivatedPair>>,
}

/// Runtime tracker recording per-layer routed expert top-`k` selections across decode tokens (`L39.2`).
#[derive(Debug)]
pub struct CoActivationTracker {
    moe_layer_indices: Vec<usize>,
    num_experts_per_layer: BTreeMap<usize, usize>,
    top_k: usize,
    per_step_routing: Vec<StepRoutingRecord>,
    max_token_step: Option<usize>,
}

fn u64_to_f64(v: u64) -> f64 {
    let [b0, b1, b2, b3, b4, b5, b6, b7] = v.to_le_bytes();
    let low = u32::from_le_bytes([b0, b1, b2, b3]);
    let high = u32::from_le_bytes([b4, b5, b6, b7]);
    f64::from(high).mul_add(4_294_967_296.0, f64::from(low))
}

fn usize_to_f64(v: usize) -> f64 {
    u64_to_f64(match u64::try_from(v).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => u64::MAX,
    })
}

impl CoActivationTracker {
    /// Initialize a co-activation tracker from a loaded [`Model`].
    #[must_use]
    pub fn new(model: &Model) -> Self {
        let mut moe_layer_indices = Vec::new();
        let mut num_experts_per_layer = BTreeMap::new();
        let mut top_k = model.config.num_experts_per_tok;

        for (idx, layer) in model.layers.iter().enumerate() {
            if let MlpModule::Moe(moe) = &layer.mlp {
                moe_layer_indices.push(idx);
                num_experts_per_layer.insert(idx, moe.num_experts);
                if top_k == 0 {
                    top_k = moe.top_k;
                }
            }
        }

        Self {
            moe_layer_indices,
            num_experts_per_layer,
            top_k,
            per_step_routing: Vec::new(),
            max_token_step: None,
        }
    }

    /// Record routed expert indices for layer `layer_idx` at token step `token_step`.
    pub fn record_layer_routing(
        &mut self,
        layer_idx: usize,
        token_step: usize,
        routed_experts: &[u32],
    ) {
        if !self.num_experts_per_layer.contains_key(&layer_idx) {
            return;
        }
        let mut sorted: Vec<usize> = routed_experts.iter().map(|&e| e as usize).collect();
        sorted.sort_unstable();
        sorted.dedup();
        self.max_token_step = Some(
            self.max_token_step
                .map_or(token_step, |prev| prev.max(token_step)),
        );
        self.per_step_routing.push(StepRoutingRecord {
            token_step,
            layer_idx,
            routed_experts: sorted,
        });
    }

    /// Record typed `ExpertId`s for layer `layer_idx` at token step `token_step`.
    pub fn record_layer_expert_ids(
        &mut self,
        layer_idx: usize,
        token_step: usize,
        routed_experts: &[ExpertId],
    ) {
        if !self.num_experts_per_layer.contains_key(&layer_idx) {
            return;
        }
        let mut sorted: Vec<usize> = routed_experts.iter().map(|e| e.get()).collect();
        sorted.sort_unstable();
        sorted.dedup();
        self.max_token_step = Some(
            self.max_token_step
                .map_or(token_step, |prev| prev.max(token_step)),
        );
        self.per_step_routing.push(StepRoutingRecord {
            token_step,
            layer_idx,
            routed_experts: sorted,
        });
    }

    fn summarize_single_layer(
        &self,
        layer_idx: usize,
        num_experts: usize,
    ) -> (LayerCoActivationSummary, Vec<CoActivatedPair>) {
        let mut matrix: BTreeMap<(usize, usize), u64> = BTreeMap::new();
        let mut layer_tokens = 0usize;
        let mut layer_total_pairs = 0u64;
        let mut layer_contiguous_pairs = 0u64;

        for rec in self
            .per_step_routing
            .iter()
            .filter(|r| r.layer_idx == layer_idx)
        {
            layer_tokens += 1;
            let exps = &rec.routed_experts;
            for (i, &a) in exps.iter().enumerate() {
                for &b in exps.get((i + 1)..).unwrap_or(&[]) {
                    let pair = if a < b { (a, b) } else { (b, a) };
                    *matrix.entry(pair).or_insert(0) += 1;
                    layer_total_pairs += 1;
                    if pair.0.abs_diff(pair.1) == 1 {
                        layer_contiguous_pairs += 1;
                    }
                }
            }
        }

        let mut pairs_vec: Vec<CoActivatedPair> = matrix
            .into_iter()
            .map(|((a, b), count)| CoActivatedPair {
                expert_a: a,
                expert_b: b,
                count,
                is_contiguous: a.abs_diff(b) == 1,
            })
            .collect();

        pairs_vec.sort_by(|x, y| {
            y.count
                .cmp(&x.count)
                .then_with(|| x.expert_a.cmp(&y.expert_a))
                .then_with(|| x.expert_b.cmp(&y.expert_b))
        });

        let top_coactivated_pairs = pairs_vec.iter().take(16).cloned().collect();
        let contiguous_pair_adjacency_rate = if layer_total_pairs > 0 {
            u64_to_f64(layer_contiguous_pairs) / u64_to_f64(layer_total_pairs)
        } else {
            0.0
        };

        (
            LayerCoActivationSummary {
                layer_idx,
                num_experts,
                top_k: self.top_k,
                total_tokens: layer_tokens,
                total_pairs: layer_total_pairs,
                contiguous_pairs: layer_contiguous_pairs,
                contiguous_pair_adjacency_rate,
                top_coactivated_pairs,
            },
            pairs_vec,
        )
    }

    /// Finalize the trace and compute pairwise co-activation counts `C_l[e_i, e_j]` and adjacency rates.
    #[must_use]
    pub fn finalize(self) -> Option<CoActivationTrace> {
        if self.moe_layer_indices.is_empty() {
            return None;
        }

        let recorded_tokens = self.max_token_step.map_or(0, |m| m + 1);
        let mut per_layer = Vec::with_capacity(self.moe_layer_indices.len());
        let mut pairwise_counts = BTreeMap::new();
        let mut total_pairs_evaluated = 0u64;
        let mut total_contiguous_pairs = 0u64;

        for &layer_idx in &self.moe_layer_indices {
            let Some(&num_experts) = self.num_experts_per_layer.get(&layer_idx) else {
                continue;
            };
            let (layer_summary, pairs_vec) = self.summarize_single_layer(layer_idx, num_experts);
            total_pairs_evaluated += layer_summary.total_pairs;
            total_contiguous_pairs += layer_summary.contiguous_pairs;
            pairwise_counts.insert(layer_idx, pairs_vec);
            per_layer.push(layer_summary);
        }

        let mean_contiguous_pair_adjacency_rate = if total_pairs_evaluated > 0 {
            u64_to_f64(total_contiguous_pairs) / u64_to_f64(total_pairs_evaluated)
        } else {
            0.0
        };

        let total_experts: usize = self.num_experts_per_layer.values().sum();
        let layers = self.num_experts_per_layer.len();
        let random_baseline_adjacency_rate = if layers > 0 && total_experts >= 2 * layers {
            (2.0 * usize_to_f64(layers)) / usize_to_f64(total_experts)
        } else {
            0.0
        };

        let summary = CoActivationSummary {
            moe_layers: self.moe_layer_indices.len(),
            top_k: self.top_k,
            recorded_tokens,
            total_pairs_evaluated,
            total_contiguous_pairs,
            mean_contiguous_pair_adjacency_rate,
            random_baseline_adjacency_rate,
            per_layer,
        };

        Some(CoActivationTrace {
            summary,
            per_step_routing: self.per_step_routing,
            pairwise_counts,
        })
    }
}

/// Initialize a benchmark [`ResidencyManager`] with `slot_pool_size` slots pre-populated up to capacity.
#[must_use]
pub fn init_benchmark_residency(model: &Model, slot_pool_size: usize) -> ResidencyManager {
    let mut residency = ResidencyManager::new(slot_pool_size);
    let mut current_slot = 0usize;
    for (layer_idx, layer) in model.layers.iter().enumerate() {
        if let MlpModule::Moe(moe) = &layer.mlp {
            let l_idx = LayerIdx::new(layer_idx);
            for expert in &moe.experts {
                if current_slot < slot_pool_size {
                    residency.mark_resident(
                        l_idx,
                        ExpertId::new(expert.expert_id),
                        SlotId::new(current_slot),
                    );
                    current_slot += 1;
                }
            }
        }
    }
    residency.reset_metrics();
    residency
}

/// Record routed expert lookups in `residency` for layer `layer_idx`.
pub fn record_residency_lookups(
    model: &Model,
    residency: &mut ResidencyManager,
    layer_idx: LayerIdx,
    routed_experts: &[u32],
) {
    if residency.num_slots() == 0 {
        return;
    }
    let bundle_bytes = model.expert_bundle_bytes() as u64;
    let mut absent_keys = Vec::new();
    for &idx in routed_experts {
        let eid = ExpertId::new(idx as usize);
        match residency.lookup(layer_idx, eid) {
            flm_stream::Residency::Resident(_) | flm_stream::Residency::Loading(_) => {}
            flm_stream::Residency::Absent => {
                absent_keys.push((layer_idx, eid));
            }
        }
    }
    if !absent_keys.is_empty()
        && let Ok(tickets) = residency.request(&absent_keys, flm_stream::Priority::High)
    {
        for ticket in tickets {
            residency.complete_ticket(ticket);
            residency.metrics_mut().bytes_loaded = residency
                .metrics()
                .bytes_loaded
                .saturating_add(bundle_bytes);
        }
    }
}

fn forward_cpu_layer_attention(
    layer_idx: usize,
    layer: &flm_model::model::DecoderLayer,
    layer_state: &mut LayerState,
    h_norm: &[f32],
    h_attn: &mut [f32],
) -> Result<()> {
    match (&layer.attention, layer_state) {
        (AttentionModule::Gqa(gqa), LayerState::Gqa(cache)) => {
            let token_pos = cache.len();
            gqa.forward(h_norm, token_pos, cache, h_attn);
        }
        (AttentionModule::Mla(mla), LayerState::Mla(cache)) => {
            let token_pos = cache.len();
            mla.forward(h_norm, token_pos, cache, h_attn);
        }
        (
            AttentionModule::Kda(kda),
            LayerState::Kda {
                conv_q,
                conv_k,
                conv_v,
                ssm,
            },
        ) => {
            kda.forward(h_norm, conv_q, conv_k, conv_v, ssm, h_attn);
        }
        _ => {
            return Err(Error::Config(format!(
                "layer {layer_idx}: attention module and state mismatch"
            )));
        }
    }
    Ok(())
}

fn forward_cpu_layer_mlp(
    model: &Model,
    (layer_idx, token_step): (usize, Option<usize>),
    layer: &flm_model::model::DecoderLayer,
    (m_in, h_mlp): (&[f32], &mut [f32]),
    tracker: &mut CoActivationTracker,
    residency: &mut ResidencyManager,
) {
    match &layer.mlp {
        MlpModule::Dense(dense) => {
            dense.forward(m_in, h_mlp);
        }
        MlpModule::Moe(moe) => {
            let routed_ids = moe.route_expert_ids(m_in);
            let routed_u32: Vec<u32> = routed_ids
                .iter()
                .map(|eid| {
                    let b = eid.get().to_le_bytes();
                    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
                })
                .collect();
            record_residency_lookups(model, residency, LayerIdx::new(layer_idx), &routed_u32);
            if let Some(step) = token_step {
                tracker.record_layer_expert_ids(layer_idx, step, &routed_ids);
            }
            moe.forward(m_in, h_mlp);
        }
    }
}

/// Execute a single-token CPU forward pass while recording routed expert co-activations and residency lookups.
///
/// # Errors
/// Returns [`Error`] if layer shapes or embedding lookups are out of bounds.
pub fn forward_cpu_token_with_tracking(
    model: &Model,
    token: u32,
    state: &mut ModelState,
    out_logits: &mut [f32],
    token_step: Option<usize>,
    tracker: &mut CoActivationTracker,
    residency: &mut ResidencyManager,
) -> Result<()> {
    let hidden_dim = model.config.hidden_size;
    state.ensure_scratch_capacity(hidden_dim);

    let ModelState {
        ref mut layers,
        ref mut h,
        ref mut h_norm,
        ref mut h_attn,
        ref mut m_in,
        ref mut h_mlp,
        ref mut last_hidden,
        ref mut final_normed,
        ..
    } = *state;

    let h = h.get_mut(..hidden_dim).ok_or_else(|| {
        Error::InvalidShape(format!("scratch buffer h smaller than {hidden_dim}"))
    })?;
    let h_norm = h_norm.get_mut(..hidden_dim).ok_or_else(|| {
        Error::InvalidShape(format!("scratch buffer h_norm smaller than {hidden_dim}"))
    })?;
    let h_attn = h_attn.get_mut(..hidden_dim).ok_or_else(|| {
        Error::InvalidShape(format!("scratch buffer h_attn smaller than {hidden_dim}"))
    })?;
    let m_in = m_in.get_mut(..hidden_dim).ok_or_else(|| {
        Error::InvalidShape(format!("scratch buffer m_in smaller than {hidden_dim}"))
    })?;
    let h_mlp = h_mlp.get_mut(..hidden_dim).ok_or_else(|| {
        Error::InvalidShape(format!("scratch buffer h_mlp smaller than {hidden_dim}"))
    })?;
    let last_hidden = last_hidden.get_mut(..hidden_dim).ok_or_else(|| {
        Error::InvalidShape(format!(
            "scratch buffer last_hidden smaller than {hidden_dim}"
        ))
    })?;
    let final_normed = final_normed.get_mut(..hidden_dim).ok_or_else(|| {
        Error::InvalidShape(format!(
            "scratch buffer final_normed smaller than {hidden_dim}"
        ))
    })?;

    let tok_idx = token as usize;
    if tok_idx >= model.word_embeddings.out_features {
        return Err(Error::Tensor(format!(
            "token id {tok_idx} is outside embedding table ({})",
            model.word_embeddings.out_features
        )));
    }
    model.word_embeddings.dequant_row(tok_idx, h);

    for (layer_idx, (layer, layer_state)) in model.layers.iter().zip(layers.iter_mut()).enumerate()
    {
        layer.input_layernorm.forward(h, h_norm);
        forward_cpu_layer_attention(layer_idx, layer, layer_state, h_norm, h_attn)?;

        for (h_val, &attn_val) in h.iter_mut().zip(h_attn.iter()) {
            *h_val += attn_val;
        }

        layer.post_attention_layernorm.forward(h, m_in);
        forward_cpu_layer_mlp(
            model,
            (layer_idx, token_step),
            layer,
            (m_in, h_mlp),
            tracker,
            residency,
        );

        for (h_val, &mlp_val) in h.iter_mut().zip(h_mlp.iter()) {
            *h_val += mlp_val;
        }

        Model::apply_t1_guard_bound(h, &model.clip_guard_counter, model.hidden_clip);
    }

    last_hidden.copy_from_slice(h);
    model.norm.forward(last_hidden, final_normed);
    if !out_logits.is_empty() {
        model.lm_head.forward(final_normed, out_logits);
    }
    Ok(())
}

/// Save a [`CoActivationTrace`] as a formatted JSON file (`L39.2`).
///
/// # Errors
/// Returns [`Error::Config`] if serialization or file writing fails.
pub fn save_coactivation_trace(trace: &CoActivationTrace, path: &Path) -> Result<()> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|e| {
            Error::Config(format!(
                "failed to create directory {}: {e}",
                parent.display()
            ))
        })?;
    }
    let json = serde_json::to_string_pretty(trace).map_err(|e| {
        Error::Config(format!(
            "failed to serialize co-activation trace to JSON: {e}"
        ))
    })?;
    std::fs::write(path, json).map_err(|e| {
        Error::Config(format!(
            "failed to write co-activation trace to {}: {e}",
            path.display()
        ))
    })?;
    tracing::info!("Wrote co-activation trace to {}", path.display());
    Ok(())
}

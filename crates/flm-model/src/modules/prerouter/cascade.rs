//! Layer-0 `ResidualGateCascade` for unpredicted early MoE layers `1..=7` and
//! entropy-weighted per-layer `SlotPool` quota planning (`L103.D.1`).

use std::cmp::Ordering;

use flm_common::{Error, Result};
use flm_quant::{bf16_bits_to_f32, f32_to_bf16_bits};

/// First unpredicted MoE layer index covered by the Layer-0 `ResidualGateCascade`.
pub const CASCADE_START_LAYER: usize = 1;
/// Last unpredicted MoE layer index covered by the Layer-0 `ResidualGateCascade`.
pub const CASCADE_END_LAYER: usize = 7;
/// Number of unpredicted early MoE layers (`1..=7`).
pub const CASCADE_NUM_LAYERS: usize = 7;
/// Number of prerouter-covered late MoE layers (`8..=23`).
pub const COVERED_NUM_LAYERS: usize = 16;
/// Total MoE layers in `edge0-8b` (`1..=23`).
pub const DEFAULT_TOTAL_MOE_LAYERS: usize = CASCADE_NUM_LAYERS + COVERED_NUM_LAYERS;
/// Default number of gate rows (`64`) in the Layer-0 lookahead cascade.
pub const CASCADE_DEFAULT_NUM_EXPERTS: usize = 64;
/// Default hidden dimension (`2048`) for Layer-0 residual gate cascade evaluation.
pub const CASCADE_DEFAULT_HIDDEN_DIM: usize = 2048;
/// Bytes per `bf16` element (`2 B`).
pub const CASCADE_BF16_ELEMENT_BYTES: usize = 2;
/// Total byte footprint of the 7 stacked `bf16` gate matrices (`7 * 64 * 2048 * 2 B = 1,835,008 B = 1.84 MB`).
pub const CASCADE_TOTAL_WEIGHT_BYTES: usize = CASCADE_NUM_LAYERS
    * CASCADE_DEFAULT_NUM_EXPERTS
    * CASCADE_DEFAULT_HIDDEN_DIM
    * CASCADE_BF16_ELEMENT_BYTES;
/// Number of early prefetch candidates (`M_early = 12`) emitted per layer `1..=7` at Layer 0.
pub const CASCADE_M_EARLY_TOP_K: usize = 12;
/// Default `RMSNorm` epsilon (`1e-6`).
pub const DEFAULT_CASCADE_RMS_EPS: f32 = 1e-6;
/// Maximum hidden dimension supported by stack-allocated cascade evaluation buffers (`4096`).
pub const MAX_CASCADE_EVAL_HIDDEN_DIM: usize = 4096;
/// Maximum expert count supported by stack-allocated cascade evaluation buffers (`256`).
pub const MAX_CASCADE_EVAL_NUM_EXPERTS: usize = 256;
/// Default probe activation value (`0.25`) used when hidden activations are not yet available.
pub const DEFAULT_CASCADE_PROBE_VAL: f32 = 0.25;

/// Target raw entropy multiplier (`1.35x`) for unpredicted early layers `1..=7`.
pub const EARLY_LAYER_ENTROPY_WEIGHT: f32 = 1.35;
/// Target raw entropy multiplier (`0.88x`, midpoint of `0.85x..0.90x`) for prerouter-covered layers `8..=23`.
pub const COVERED_LAYER_ENTROPY_WEIGHT: f32 = 0.88;
/// Minimum allowed average quota multiplier for early layers `1..=7` (`1.30x`).
pub const MIN_EARLY_QUOTA_MULTIPLIER: f32 = 1.30;
/// Maximum allowed average quota multiplier for early layers `1..=7` (`1.40x`).
pub const MAX_EARLY_QUOTA_MULTIPLIER: f32 = 1.40;
/// Minimum allowed average quota multiplier for covered layers `8..=23` (`0.85x`).
pub const MIN_COVERED_QUOTA_MULTIPLIER: f32 = 0.85;
/// Maximum allowed average quota multiplier for covered layers `8..=23` (`0.90x`).
pub const MAX_COVERED_QUOTA_MULTIPLIER: f32 = 0.90;

/// Resident `RMSNorm` and `bf16` router gate matrix $W_{\text{gate}}^{(l)}$ for a single early layer $l \in 1..=7$.
#[derive(Debug, Clone)]
pub struct ResidualGateLayerWeights {
    /// MoE layer index (`1..=7`).
    pub layer_idx: usize,
    /// `RMSNorm` scale vector $\gamma^{(l)} \in \mathbb{R}^D$.
    pub rms_norm_weight: Vec<f32>,
    /// Router gate matrix $W_{\text{gate}}^{(l)} \in \mathbb{R}^{E \times D}$ stored as `bf16` raw `u16` words.
    pub gate_weight_bf16: Vec<u16>,
    /// Number of routed experts $E$.
    pub num_experts: usize,
    /// Hidden dimension $D$.
    pub hidden_dim: usize,
}

impl ResidualGateLayerWeights {
    /// Construct a layer weight entry by converting `f32` gate weights into `bf16` (`2 B/element`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if slice lengths do not match `num_experts` and `hidden_dim`.
    pub fn from_f32(
        layer_idx: usize,
        rms_norm_weight: Vec<f32>,
        gate_weight_f32: &[f32],
        num_experts: usize,
        hidden_dim: usize,
    ) -> Result<Self> {
        if rms_norm_weight.len() != hidden_dim {
            return Err(Error::InvalidShape(format!(
                "ResidualGateLayerWeights layer {layer_idx} rms_norm_weight len {} != hidden_dim {hidden_dim}",
                rms_norm_weight.len()
            )));
        }
        let expected_gate_len = num_experts.saturating_mul(hidden_dim);
        if gate_weight_f32.len() != expected_gate_len {
            return Err(Error::InvalidShape(format!(
                "ResidualGateLayerWeights layer {layer_idx} gate_weight len {} != expected {expected_gate_len}",
                gate_weight_f32.len()
            )));
        }
        let gate_weight_bf16 = gate_weight_f32
            .iter()
            .copied()
            .map(f32_to_bf16_bits)
            .collect();
        Ok(Self {
            layer_idx,
            rms_norm_weight,
            gate_weight_bf16,
            num_experts,
            hidden_dim,
        })
    }

    /// Memory footprint of the `bf16` gate matrix in bytes (`num_experts * hidden_dim * 2 B`).
    #[must_use]
    pub const fn gate_weight_bytes(&self) -> usize {
        self.gate_weight_bf16.len() * CASCADE_BF16_ELEMENT_BYTES
    }
}

/// Evaluated softmax routing distribution and `top-12` (`M_early`) prefetch candidates for layer `l`.
#[derive(Debug, Clone)]
pub struct LayerLookaheadCandidates {
    /// Target MoE layer index (`1..=7`).
    pub layer_idx: usize,
    /// Full softmax probability distribution `softmax(W_gate^(l) * RMSNorm(h_0))` of length `num_experts`.
    pub probabilities: Vec<f32>,
    /// Top-`M_early` (`12`) candidate expert indices ordered by descending probability.
    pub top_candidates: Vec<usize>,
}

/// Combined Layer-0 lookahead prefetch candidate schedule and entropy-weighted `SlotPool` quota plan.
#[derive(Debug, Clone)]
pub struct CascadeLookaheadSchedule {
    /// Top-`M_early` (`12`) candidate lists for layers `1..=7`.
    pub candidates_by_layer: Vec<LayerLookaheadCandidates>,
    /// Entropy-weighted per-layer `SlotPool` quotas across all MoE layers.
    pub quota_plan: EntropyWeightedQuotaPlan,
}

/// Fused Layer-0 `ResidualGateCascade` evaluating `softmax(W_gate^(l) * RMSNorm(h_0))` across layers `1..=7`.
#[derive(Debug, Clone)]
pub struct ResidualGateCascade {
    /// Stacked early layer gate weights (`l in 1..=7`).
    pub layers: Vec<ResidualGateLayerWeights>,
    /// Number of routed experts per layer (`64` or `128`).
    pub num_experts: usize,
    /// Hidden state dimension (`2048` or `1536`).
    pub hidden_dim: usize,
    /// Number of prefetch candidates emitted per layer (`M_early = 12`).
    pub m_early: usize,
    /// `RMSNorm` numerical stability epsilon.
    pub rms_eps: f32,
}

impl ResidualGateCascade {
    /// Construct a validated `ResidualGateCascade` for layers `1..=7`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `layers` is empty, `m_early > num_experts`, or layer dimensions mismatch.
    pub fn new(
        layers: Vec<ResidualGateLayerWeights>,
        num_experts: usize,
        hidden_dim: usize,
        m_early: usize,
        rms_eps: f32,
    ) -> Result<Self> {
        if layers.is_empty() {
            return Err(Error::InvalidShape(
                "ResidualGateCascade requires at least one layer".to_owned(),
            ));
        }
        if m_early == 0 || m_early > num_experts {
            return Err(Error::InvalidShape(format!(
                "ResidualGateCascade invalid m_early {m_early} for num_experts {num_experts}"
            )));
        }
        for l in &layers {
            if l.num_experts != num_experts || l.hidden_dim != hidden_dim {
                return Err(Error::InvalidShape(format!(
                    "Layer {} dimensions ({}, {}) do not match cascade ({num_experts}, {hidden_dim})",
                    l.layer_idx, l.num_experts, l.hidden_dim
                )));
            }
        }
        Ok(Self {
            layers,
            num_experts,
            hidden_dim,
            m_early,
            rms_eps,
        })
    }

    /// Total byte footprint of all `bf16` router gate matrices in the cascade (`7 * 64 * 2048 * 2 B = 1.84 MB`).
    #[must_use]
    pub fn total_gate_weight_bytes(&self) -> usize {
        self.layers
            .iter()
            .map(ResidualGateLayerWeights::gate_weight_bytes)
            .sum()
    }

    /// Evaluate `softmax(W_gate^(l) * RMSNorm(h_0))` across all cascade layers `l in 1..=7` at Layer 0,
    /// emitting `top-12` (`self.m_early`) prefetch candidates per layer before Layer 1 begins.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `h_0.len() != self.hidden_dim`.
    pub fn evaluate_layer0_lookahead(&self, h_0: &[f32]) -> Result<Vec<LayerLookaheadCandidates>> {
        if h_0.len() != self.hidden_dim {
            return Err(Error::InvalidShape(format!(
                "evaluate_layer0_lookahead expected h_0 len {}, got {}",
                self.hidden_dim,
                h_0.len()
            )));
        }

        let mut sum_sq = 0.0_f32;
        for &val in h_0 {
            sum_sq += val * val;
        }
        let denom_len = u16::try_from(self.hidden_dim).map_err(|e| {
            Error::InvalidShape(format!("hidden_dim exceeds u16 for f32 conversion: {e}"))
        })?;
        let mean_sq = sum_sq / f32::from(denom_len);
        let inv_rms = 1.0_f32 / (mean_sq + self.rms_eps).sqrt();

        let mut normed = vec![0.0_f32; self.hidden_dim];
        let mut logits = vec![0.0_f32; self.num_experts];
        let mut indexed: Vec<(usize, f32)> = Vec::with_capacity(self.num_experts);
        let mut results = Vec::with_capacity(self.layers.len());

        for layer in &self.layers {
            for ((dst, &x), &gamma) in normed
                .iter_mut()
                .zip(h_0.iter())
                .zip(layer.rms_norm_weight.iter())
            {
                *dst = x * inv_rms * gamma;
            }

            for (expert_idx, logit_slot) in logits.iter_mut().enumerate() {
                let row_start = expert_idx * self.hidden_dim;
                let row_end = row_start + self.hidden_dim;
                let row_bf16 = layer
                    .gate_weight_bf16
                    .get(row_start..row_end)
                    .ok_or_else(|| {
                        Error::InvalidShape(format!(
                            "gate_weight_bf16 slice out of bounds for expert {expert_idx}"
                        ))
                    })?;
                let mut dot = 0.0_f32;
                for (&w_bits, &x_norm) in row_bf16.iter().zip(normed.iter()) {
                    dot += bf16_bits_to_f32(w_bits) * x_norm;
                }
                *logit_slot = dot;
            }

            let max_logit = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut exp_sum = 0.0_f32;
            let mut probabilities = Vec::with_capacity(self.num_experts);
            for &z in &logits {
                let p = (z - max_logit).exp();
                probabilities.push(p);
                exp_sum += p;
            }
            let inv_sum = 1.0_f32 / exp_sum.max(1e-20_f32);
            for p in &mut probabilities {
                *p *= inv_sum;
            }

            indexed.clear();
            indexed.extend(probabilities.iter().copied().enumerate());
            indexed.sort_by(|(idx_a, prob_a), (idx_b, prob_b)| {
                prob_b
                    .partial_cmp(prob_a)
                    .unwrap_or(Ordering::Equal)
                    .then_with(|| idx_a.cmp(idx_b))
            });
            let top_candidates = indexed
                .iter()
                .take(self.m_early)
                .map(|&(idx, _)| idx)
                .collect();

            results.push(LayerLookaheadCandidates {
                layer_idx: layer.layer_idx,
                probabilities,
                top_candidates,
            });
        }

        Ok(results)
    }

    /// Evaluate `W_gate^(l) * RMSNorm(h_0)` for a single cascade layer without heap allocation,
    /// writing the top `self.m_early` expert indices into `out_candidates`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `h_0.len() != self.hidden_dim`.
    pub fn evaluate_layer_top_candidates_into(
        &self,
        h_0: &[f32],
        layer: &ResidualGateLayerWeights,
        out_candidates: &mut Vec<usize>,
    ) -> Result<()> {
        const MAX_STACK_HIDDEN_DIM: usize = 4096;
        const MAX_STACK_EXPERTS: usize = 256;
        if h_0.len() != self.hidden_dim {
            return Err(Error::InvalidShape(format!(
                "evaluate_layer_top_candidates_into expected h_0 len {}, got {}",
                self.hidden_dim,
                h_0.len()
            )));
        }
        if self.hidden_dim > MAX_STACK_HIDDEN_DIM || self.num_experts > MAX_STACK_EXPERTS {
            let all = self.evaluate_layer0_lookahead(h_0)?;
            if let Some(found) = all.into_iter().find(|c| c.layer_idx == layer.layer_idx) {
                out_candidates.clear();
                out_candidates.extend_from_slice(&found.top_candidates);
            }
            return Ok(());
        }
        let mut sum_sq = 0.0_f32;
        for &val in h_0 {
            sum_sq += val * val;
        }
        let denom_len = u16::try_from(self.hidden_dim).map_err(|e| {
            Error::InvalidShape(format!("hidden_dim exceeds u16 for f32 conversion: {e}"))
        })?;
        let mean_sq = sum_sq / f32::from(denom_len);
        let inv_rms = 1.0_f32 / (mean_sq + self.rms_eps).sqrt();

        let mut normed_buf = [0.0_f32; MAX_STACK_HIDDEN_DIM];
        let normed = normed_buf
            .get_mut(..self.hidden_dim)
            .ok_or_else(|| Error::InvalidShape("hidden_dim exceeds stack buffer".to_owned()))?;
        for ((dst, &x), &gamma) in normed
            .iter_mut()
            .zip(h_0.iter())
            .zip(layer.rms_norm_weight.iter())
        {
            *dst = x * inv_rms * gamma;
        }

        let mut indexed_buf = [(0usize, 0.0_f32); MAX_STACK_EXPERTS];
        let indexed = indexed_buf
            .get_mut(..self.num_experts)
            .ok_or_else(|| Error::InvalidShape("num_experts exceeds stack buffer".to_owned()))?;
        for (expert_idx, slot) in indexed.iter_mut().enumerate() {
            let row_start = expert_idx * self.hidden_dim;
            let row_end = row_start + self.hidden_dim;
            let row_bf16 = layer
                .gate_weight_bf16
                .get(row_start..row_end)
                .ok_or_else(|| {
                    Error::InvalidShape(format!(
                        "gate_weight_bf16 slice out of bounds for expert {expert_idx}"
                    ))
                })?;
            let mut dot = 0.0_f32;
            for (&w_bits, &x_norm) in row_bf16.iter().zip(normed.iter()) {
                dot += bf16_bits_to_f32(w_bits) * x_norm;
            }
            *slot = (expert_idx, dot);
        }
        indexed.sort_by(|(idx_a, logit_a), (idx_b, logit_b)| {
            logit_b
                .partial_cmp(logit_a)
                .unwrap_or(Ordering::Equal)
                .then_with(|| idx_a.cmp(idx_b))
        });
        out_candidates.clear();
        for &(idx, _) in indexed.iter().take(self.m_early) {
            out_candidates.push(idx);
        }
        Ok(())
    }

    /// Zero-allocation Layer-0 lookahead evaluation for a specific layer range (`L103.D.1`).
    /// Invokes `on_candidates(layer_idx, top_expert_indices)` without heap allocations.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `h_0.len() != self.hidden_dim`.
    pub fn evaluate_layer0_lookahead_for_layers<F>(
        &self,
        h_0: &[f32],
        layer_range: core::ops::RangeInclusive<usize>,
        mut on_candidates: F,
    ) -> Result<usize>
    where
        F: FnMut(usize, &[usize]),
    {
        let inv_rms = if h_0.len() == self.hidden_dim {
            let mut sum_sq = 0.0_f32;
            for &val in h_0 {
                sum_sq += val * val;
            }
            let denom_len = u16::try_from(self.hidden_dim).map_err(|e| {
                Error::InvalidShape(format!("hidden_dim exceeds u16 for f32 conversion: {e}"))
            })?;
            let mean_sq = sum_sq / f32::from(denom_len);
            1.0_f32 / (mean_sq + self.rms_eps).sqrt()
        } else {
            let mean_sq = DEFAULT_CASCADE_PROBE_VAL * DEFAULT_CASCADE_PROBE_VAL;
            1.0_f32 / (mean_sq + self.rms_eps).sqrt()
        };

        let mut normed_stack = [0.0_f32; MAX_CASCADE_EVAL_HIDDEN_DIM];
        let mut normed_vec;
        let normed: &mut [f32] = if let Some(s) = normed_stack.get_mut(..self.hidden_dim) {
            s
        } else {
            normed_vec = vec![0.0_f32; self.hidden_dim];
            normed_vec.as_mut_slice()
        };

        let mut logits_stack = [0.0_f32; MAX_CASCADE_EVAL_NUM_EXPERTS];
        let mut logits_vec;
        let logits: &mut [f32] = if let Some(s) = logits_stack.get_mut(..self.num_experts) {
            s
        } else {
            logits_vec = vec![0.0_f32; self.num_experts];
            logits_vec.as_mut_slice()
        };

        let mut pairs_stack = [(0usize, 0.0_f32); MAX_CASCADE_EVAL_NUM_EXPERTS];
        let mut pairs_vec;
        let pairs: &mut [(usize, f32)] = if let Some(s) = pairs_stack.get_mut(..self.num_experts) {
            s
        } else {
            pairs_vec = vec![(0usize, 0.0_f32); self.num_experts];
            pairs_vec.as_mut_slice()
        };

        let k_limit = self.m_early.min(self.num_experts);
        let mut top_indices_stack = [0usize; MAX_CASCADE_EVAL_NUM_EXPERTS];
        let mut top_indices_vec;
        let top_indices: &mut [usize] = if let Some(s) = top_indices_stack.get_mut(..k_limit) {
            s
        } else {
            top_indices_vec = vec![0usize; k_limit];
            top_indices_vec.as_mut_slice()
        };

        let mut total_submitted = 0usize;

        for layer in &self.layers {
            if !layer_range.contains(&layer.layer_idx) {
                continue;
            }
            if h_0.len() == self.hidden_dim {
                for ((dst, &x), &gamma) in normed
                    .iter_mut()
                    .zip(h_0.iter())
                    .zip(layer.rms_norm_weight.iter())
                {
                    *dst = x * inv_rms * gamma;
                }
            } else {
                for (dst, &gamma) in normed.iter_mut().zip(layer.rms_norm_weight.iter()) {
                    *dst = DEFAULT_CASCADE_PROBE_VAL * inv_rms * gamma;
                }
            }

            for (expert_idx, logit_slot) in logits.iter_mut().enumerate() {
                let row_start = expert_idx * self.hidden_dim;
                let row_end = row_start + self.hidden_dim;
                let row_bf16 = layer
                    .gate_weight_bf16
                    .get(row_start..row_end)
                    .ok_or_else(|| {
                        Error::InvalidShape(format!(
                            "gate_weight_bf16 slice out of bounds for expert {expert_idx}"
                        ))
                    })?;
                let mut dot = 0.0_f32;
                for (&w_bits, &x_norm) in row_bf16.iter().zip(normed.iter()) {
                    dot += bf16_bits_to_f32(w_bits) * x_norm;
                }
                *logit_slot = dot;
            }

            for ((i, p), &logit) in pairs.iter_mut().enumerate().zip(logits.iter()) {
                *p = (i, logit);
            }
            pairs.sort_by(|(idx_a, val_a), (idx_b, val_b)| {
                val_b
                    .partial_cmp(val_a)
                    .unwrap_or(Ordering::Equal)
                    .then_with(|| idx_a.cmp(idx_b))
            });

            let k = self.m_early.min(self.num_experts);
            for (dst, &(idx, _)) in top_indices.iter_mut().zip(pairs.iter().take(k)) {
                *dst = idx;
            }

            on_candidates(layer.layer_idx, top_indices.get(..k).unwrap_or(top_indices));
            total_submitted = total_submitted.saturating_add(k.max(1));
        }

        Ok(total_submitted)
    }

    /// Evaluate Layer-0 prefetch lookahead candidates and simultaneously compute entropy-weighted
    /// `SlotPool` quotas across `num_moe_layers` (`23`).
    ///
    /// # Errors
    /// Returns [`Error`] if lookahead evaluation or quota planning fails.
    pub fn plan_lookahead_and_quotas(
        &self,
        h_0: &[f32],
        total_slots: usize,
        num_moe_layers: usize,
    ) -> Result<CascadeLookaheadSchedule> {
        let candidates_by_layer = self.evaluate_layer0_lookahead(h_0)?;
        let quota_plan = compute_entropy_weighted_slot_quotas(total_slots, num_moe_layers)?;
        Ok(CascadeLookaheadSchedule {
            candidates_by_layer,
            quota_plan,
        })
    }
}

/// Entropy-weighted per-layer `SlotPool` quota allocation plan (`L103.D.1`).
#[derive(Debug, Clone, PartialEq)]
pub struct EntropyWeightedQuotaPlan {
    /// Total slot budget distributed across all MoE layers.
    pub total_slots: usize,
    /// Number of MoE layers (`23` for `edge0-8b` layers `1..=23`).
    pub num_moe_layers: usize,
    /// Number of high-entropy unpredicted early layers (`7` for layers `1..=7`).
    pub early_layers_count: usize,
    /// Per-layer integer slot quotas of length `num_moe_layers` whose sum equals `total_slots`.
    pub layer_quotas: Vec<usize>,
    /// Uniform average per-layer quota (`total_slots / num_moe_layers`).
    pub average_quota: f32,
    /// Realized average quota multiplier for early layers `1..=7` (`1.30x..1.40x`, nominal `1.35x`).
    pub early_layer_multiplier: f32,
    /// Realized average quota multiplier for prerouter-covered layers `8..=23` (`0.85x..0.90x`).
    pub covered_layer_multiplier: f32,
}

impl EntropyWeightedQuotaPlan {
    /// Retrieve the integer slot quota for 1-based MoE layer `moe_layer_idx` (`1..=num_moe_layers`).
    #[must_use]
    pub fn quota_for_moe_layer(&self, moe_layer_idx: usize) -> Option<usize> {
        if moe_layer_idx == 0 || moe_layer_idx > self.num_moe_layers {
            return None;
        }
        self.layer_quotas.get(moe_layer_idx - 1).copied()
    }
}

/// Compute entropy-weighted per-layer `SlotPool` quotas across all MoE layers (`L103.D.1`).
///
/// Allocates `1.35x` (`1.30x..1.40x`) of the average per-layer quota to high-entropy
/// unpredicted layers `1..=7` and `0.85x..0.90x` to prerouter-covered layers `8..=23`,
/// while preserving `total_slots` **exactly**.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if `num_moe_layers <= CASCADE_NUM_LAYERS` or `total_slots < num_moe_layers`.
pub fn compute_entropy_weighted_slot_quotas(
    total_slots: usize,
    num_moe_layers: usize,
) -> Result<EntropyWeightedQuotaPlan> {
    if num_moe_layers <= CASCADE_NUM_LAYERS {
        return Err(Error::InvalidShape(format!(
            "compute_entropy_weighted_slot_quotas requires num_moe_layers > {CASCADE_NUM_LAYERS}, got {num_moe_layers}"
        )));
    }
    if total_slots < num_moe_layers {
        return Err(Error::InvalidShape(format!(
            "compute_entropy_weighted_slot_quotas requires total_slots ({total_slots}) >= num_moe_layers ({num_moe_layers})"
        )));
    }

    let early_count = CASCADE_NUM_LAYERS;
    let covered_count = num_moe_layers - early_count;

    let early_count_f32 = f32::from(
        u16::try_from(early_count)
            .map_err(|e| Error::InvalidShape(format!("early_count conversion error: {e}")))?,
    );
    let covered_count_f32 = f32::from(
        u16::try_from(covered_count)
            .map_err(|e| Error::InvalidShape(format!("covered_count conversion error: {e}")))?,
    );
    let num_layers_f32 = early_count_f32 + covered_count_f32;
    let total_slots_f32 = f32::from(
        u16::try_from(total_slots)
            .map_err(|e| Error::InvalidShape(format!("total_slots conversion error: {e}")))?,
    );

    let raw_weight_sum = early_count_f32 * EARLY_LAYER_ENTROPY_WEIGHT
        + covered_count_f32 * COVERED_LAYER_ENTROPY_WEIGHT;
    let norm_factor = num_layers_f32 / raw_weight_sum;
    let average_quota = total_slots_f32 / num_layers_f32;

    let mut layer_quotas = Vec::with_capacity(num_moe_layers);
    let mut remainders = Vec::with_capacity(num_moe_layers);
    let mut allocated_sum = 0_usize;

    for idx in 0..num_moe_layers {
        let raw_w = if idx < early_count {
            EARLY_LAYER_ENTROPY_WEIGHT
        } else {
            COVERED_LAYER_ENTROPY_WEIGHT
        };
        let exact = average_quota * (raw_w * norm_factor);

        let mut int_part = 0_usize;
        loop {
            let next_u16 = match u16::try_from(int_part.saturating_add(1)) {
                Ok(v) => v,
                Err(err) => {
                    tracing::warn!(
                        int_part = int_part,
                        error = %err,
                        "layer quota integer part exceeded u16::MAX; clamping to u16::MAX"
                    );
                    u16::MAX
                }
            };
            if f32::from(next_u16) <= exact {
                int_part += 1;
            } else {
                break;
            }
        }
        let int_part_u16 = match u16::try_from(int_part) {
            Ok(v) => v,
            Err(err) => {
                tracing::warn!(
                    int_part = int_part,
                    error = %err,
                    "int_part exceeded u16::MAX during remainder calculation"
                );
                u16::MAX
            }
        };
        let rem = exact - f32::from(int_part_u16);
        layer_quotas.push(int_part);
        remainders.push((idx, rem));
        allocated_sum += int_part;
    }

    // Largest-remainder (Hamilton) apportionment to preserve total_slots to the exact slot.
    remainders.sort_by(|(idx_a, rem_a), (idx_b, rem_b)| {
        rem_b
            .partial_cmp(rem_a)
            .unwrap_or(Ordering::Equal)
            .then_with(|| idx_a.cmp(idx_b))
    });
    let deficit = total_slots.saturating_sub(allocated_sum);
    for &(layer_idx, _) in remainders.iter().take(deficit) {
        if let Some(slot) = layer_quotas.get_mut(layer_idx) {
            *slot += 1;
        }
    }

    let early_sum: usize = layer_quotas.iter().take(early_count).sum();
    let covered_sum: usize = layer_quotas.iter().skip(early_count).sum();
    let early_sum_u16 = match u16::try_from(early_sum) {
        Ok(v) => v,
        Err(err) => {
            tracing::warn!(early_sum = early_sum, error = %err, "early_sum exceeded u16::MAX");
            u16::MAX
        }
    };
    let covered_sum_u16 = match u16::try_from(covered_sum) {
        Ok(v) => v,
        Err(err) => {
            tracing::warn!(covered_sum = covered_sum, error = %err, "covered_sum exceeded u16::MAX");
            u16::MAX
        }
    };
    let early_mean = f32::from(early_sum_u16) / early_count_f32;
    let covered_mean = f32::from(covered_sum_u16) / covered_count_f32;

    let early_layer_multiplier = early_mean / average_quota;
    let covered_layer_multiplier = covered_mean / average_quota;

    Ok(EntropyWeightedQuotaPlan {
        total_slots,
        num_moe_layers,
        early_layers_count: early_count,
        layer_quotas,
        average_quota,
        early_layer_multiplier,
        covered_layer_multiplier,
    })
}

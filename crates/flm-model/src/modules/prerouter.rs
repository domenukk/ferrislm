//! Trained prerouter head loaded from adapter file: `linear_init + fc2(gelu_erf(fc1(feats)))`.

use std::collections::{BTreeSet, HashMap};

use flm_common::Result;
use flm_safetensors::SafeTensors;

use crate::{
    constants::{NUM_EXPERTS, PREROUTER_FEAT_DIM, PREROUTER_HIDDEN_DIM},
    modules::linear::Linear,
};

const MAX_STACK_EXPERTS: usize = 512;
const SUFFIX_LINEAR_INIT_WEIGHT: &str = ".linear_init.weight";
/// Initial value of freshly sized scratch activations and logits.
const ZERO_LOGIT: f32 = 0.0;

/// Mode determining which top-K indices populate the feature one-hot vector (TODO L4.12).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FeatureTopKMode {
    /// Use the executed top-K indices actually routed by the block (production default).
    #[default]
    Executed,
    /// Recompute teacher top-K from the unperturbed router gate.
    Teacher,
}

/// Caller-owned workspace for [`PrerouterHead::forward_into`] (`L100.A.6`): the `fc1`
/// activation and the MLP logits, sized once for a head's `hidden_dim` and `num_experts`.
#[derive(Debug, Clone, Default)]
pub struct PrerouterScratch {
    hidden: Vec<f32>,
    mlp_logits: Vec<f32>,
}

impl PrerouterScratch {
    /// Size the workspace for `head`. Allocates only when `head` needs more capacity than any
    /// head this workspace was fitted to before.
    pub fn fit(&mut self, head: &PrerouterHead) {
        self.hidden.resize(head.hidden_dim, ZERO_LOGIT);
        self.mlp_logits.resize(head.num_experts, ZERO_LOGIT);
    }

    /// `true` when the workspace is sized exactly for `head`.
    #[must_use]
    pub const fn fits(&self, head: &PrerouterHead) -> bool {
        self.hidden.len() == head.hidden_dim && self.mlp_logits.len() == head.num_experts
    }
}

/// A single trained prerouter prediction head owned by a specific layer.
#[derive(Debug, Clone)]
pub struct PrerouterHead {
    /// Owner layer index.
    pub owner_layer: usize,
    /// Feature input dimension (`hidden_size + 2 * num_experts`).
    pub feat_dim: usize,
    /// Hidden dimension (e.g. `512`).
    pub hidden_dim: usize,
    /// Prediction output dimension (`num_experts` logits).
    pub num_experts: usize,

    /// Residual linear path: `feat_dim -> num_experts`.
    pub linear_init: Linear,
    /// First MLP layer: `feat_dim -> hidden_dim`.
    pub fc1: Linear,
    /// Second MLP layer: `hidden_dim -> num_experts`.
    pub fc2: Linear,

    /// Configured feature top-k mode.
    pub mode: FeatureTopKMode,
}

impl PrerouterHead {
    /// Create a new `PrerouterHead` instance deriving dimensions from the linear projections.
    ///
    /// # Panics
    /// Panics if the dimensions of `linear_init`, `fc1`, or `fc2` are inconsistent with one another.
    #[must_use]
    pub fn new(
        owner_layer: usize,
        linear_init: Linear,
        fc1: Linear,
        fc2: Linear,
        mode: FeatureTopKMode,
    ) -> Self {
        assert_eq!(linear_init.in_features, fc1.in_features);
        assert_eq!(linear_init.out_features, fc2.out_features);
        assert_eq!(fc1.out_features, fc2.in_features);

        let feat_dim = linear_init.in_features;
        let hidden_dim = fc1.out_features;
        let num_experts = linear_init.out_features;

        Self {
            owner_layer,
            feat_dim,
            hidden_dim,
            num_experts,
            linear_init,
            fc1,
            fc2,
            mode,
        }
    }

    /// Construct the feature vector `[h || oh_cur (num_experts) || oh_prev (num_experts)]`
    /// for this head's `num_experts`.
    #[must_use]
    pub fn build_head_features(
        &self,
        h: &[f32],
        topk_cur: Option<&[usize]>,
        topk_prev: Option<&[usize]>,
    ) -> Vec<f32> {
        Self::build_features_with_experts(h, self.num_experts, topk_cur, topk_prev)
    }

    /// Construct the feature vector `[h || oh_cur || oh_prev]` for an arbitrary `num_experts`.
    #[must_use]
    pub fn build_features_with_experts(
        h: &[f32],
        num_experts: usize,
        topk_cur: Option<&[usize]>,
        topk_prev: Option<&[usize]>,
    ) -> Vec<f32> {
        let feat_dim = h.len() + 2 * num_experts;
        let mut feats = Vec::with_capacity(feat_dim);
        feats.extend_from_slice(h);

        if num_experts <= MAX_STACK_EXPERTS {
            let mut oh_cur = [0.0f32; MAX_STACK_EXPERTS];
            if let Some(cur) = topk_cur {
                for &idx in cur {
                    if idx < num_experts
                        && let Some(slot) = oh_cur.get_mut(idx)
                    {
                        *slot = 1.0;
                    }
                }
            }
            feats.extend_from_slice(oh_cur.get(..num_experts).unwrap_or(&[]));

            let mut oh_prev = [0.0f32; MAX_STACK_EXPERTS];
            if let Some(prev) = topk_prev {
                for &idx in prev {
                    if idx < num_experts
                        && let Some(slot) = oh_prev.get_mut(idx)
                    {
                        *slot = 1.0;
                    }
                }
            }
            feats.extend_from_slice(oh_prev.get(..num_experts).unwrap_or(&[]));
        } else {
            let mut oh_cur = vec![0.0f32; num_experts];
            if let Some(cur) = topk_cur {
                for &idx in cur {
                    if let Some(slot) = oh_cur.get_mut(idx) {
                        *slot = 1.0;
                    }
                }
            }
            feats.extend_from_slice(&oh_cur);

            let mut oh_prev = vec![0.0f32; num_experts];
            if let Some(prev) = topk_prev {
                for &idx in prev {
                    if let Some(slot) = oh_prev.get_mut(idx) {
                        *slot = 1.0;
                    }
                }
            }
            feats.extend_from_slice(&oh_prev);
        }

        feats
    }

    /// Construct the default feature vector using `NUM_EXPERTS`.
    #[must_use]
    pub fn build_features(
        h: &[f32],
        topk_cur: Option<&[usize]>,
        topk_prev: Option<&[usize]>,
    ) -> Vec<f32> {
        Self::build_features_with_experts(h, NUM_EXPERTS, topk_cur, topk_prev)
    }

    /// Create a freshly-sized [`PrerouterScratch`] workspace for this head (`L100.A.6`).
    #[must_use]
    pub fn new_scratch(&self) -> PrerouterScratch {
        let mut scratch = PrerouterScratch::default();
        scratch.fit(self);
        scratch
    }

    /// Quantize this `PrerouterHead` into a 4-bit affine [`QuantizedPrerouterHead`] (`group_size = 64`, `L103.E.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if any projection dimension is invalid for 4-bit group quantization.
    pub fn to_quantized(&self) -> Result<QuantizedPrerouterHead> {
        QuantizedPrerouterHead::from_head(self)
    }

    /// Evaluate the prerouter head to predict next-layer expert logits:
    /// `logits = linear_init(feats) + fc2(gelu_erf(fc1(feats)))`.
    ///
    /// # Panics
    /// Panics if `feats.len != self.feat_dim` or `logits.len != self.num_experts`.
    pub fn forward(&self, feats: &[f32], logits: &mut [f32]) {
        let mut scratch = PrerouterScratch::default();
        scratch.fit(self);
        self.forward_into(feats, logits, &mut scratch);
    }

    /// Evaluate the prerouter head into `logits` using caller-owned [`PrerouterScratch`] (`L100.A.6`).
    ///
    /// # Panics
    /// Panics if `feats.len != self.feat_dim`, `logits.len != self.num_experts`, or `!scratch.fits(self)`.
    pub fn forward_into(&self, feats: &[f32], logits: &mut [f32], scratch: &mut PrerouterScratch) {
        assert_eq!(feats.len(), self.feat_dim);
        assert_eq!(logits.len(), self.num_experts);
        assert!(scratch.fits(self));

        let mut inputs = flm_ops::kernels::prerouter::PrerouterCpuInputs {
            in_feats: feats,
            w_init: &self.linear_init.weight,
            w_fc1: &self.fc1.weight,
            w_fc2: &self.fc2.weight,
            feat_dim: self.feat_dim,
            hidden_dim: self.hidden_dim,
            num_experts: self.num_experts,
            out_logits: logits,
        };
        flm_ops::kernels::prerouter::prerouter_cpu(&mut inputs);
    }

    /// Predict expert logits from hidden state `h` without prior routing context (`L83.A.8`).
    ///
    /// Evaluates the head across single-token `[hidden_dim]` or batched `[M * hidden_dim]` rows.
    #[must_use]
    pub fn predict_from_hidden(&self, h: &[f32]) -> Vec<f32> {
        let hidden_size = self.feat_dim.saturating_sub(2 * self.num_experts);
        if hidden_size == 0 || h.is_empty() {
            return Vec::new();
        }
        if h.len() == self.feat_dim {
            let mut logits = vec![ZERO_LOGIT; self.num_experts];
            self.forward(h, &mut logits);
            return logits;
        }
        let num_rows = h.len().div_euclid(hidden_size);
        if num_rows == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(num_rows * self.num_experts);
        let mut row_logits = vec![ZERO_LOGIT; self.num_experts];
        let mut scratch = self.new_scratch();
        for chunk in h.chunks_exact(hidden_size) {
            let feats = self.build_head_features(chunk, None, None);
            self.forward_into(&feats, &mut row_logits, &mut scratch);
            out.extend_from_slice(&row_logits);
        }
        out
    }

    /// Predict the deduplicated union of top-$k$ experts for layer `L + 1` across `M` rows of `H_mid`,
    /// sorted descending by aggregate gate mass (`L83.A.8`).
    #[must_use]
    pub fn predict_union_experts_from_hidden(
        &self,
        h_mid: &[f32],
        top_k: usize,
    ) -> Vec<flm_common::ExpertId> {
        let hidden_size = self.feat_dim.saturating_sub(2 * self.num_experts);
        if hidden_size == 0 || h_mid.is_empty() {
            return Vec::new();
        }
        let num_rows = h_mid.len().div_euclid(hidden_size);
        if num_rows == 0 {
            return Vec::new();
        }
        let mut agg_mass = vec![ZERO_LOGIT; self.num_experts];
        let mut active_union = BTreeSet::new();

        let mut row_logits = vec![ZERO_LOGIT; self.num_experts];
        let mut scratch = self.new_scratch();

        for chunk in h_mid.chunks_exact(hidden_size) {
            let feats = self.build_head_features(chunk, None, None);
            self.forward_into(&feats, &mut row_logits, &mut scratch);

            let mut row_scored: Vec<(usize, f32)> =
                row_logits.iter().copied().enumerate().collect();
            row_scored.sort_by(|&(i1, s1), &(i2, s2)| s2.total_cmp(&s1).then_with(|| i1.cmp(&i2)));

            let k = top_k.min(self.num_experts);
            if let Some(top_slice) = row_scored.get(..k) {
                let max_score = top_slice
                    .iter()
                    .map(|&(_, s)| s)
                    .fold(f32::NEG_INFINITY, f32::max);
                let mut sum_exp = ZERO_LOGIT;
                for &(_, s) in top_slice {
                    sum_exp += (s - max_score).exp();
                }
                if sum_exp > ZERO_LOGIT {
                    for &(idx, s) in top_slice {
                        let prob = (s - max_score).exp() / sum_exp;
                        if let Some(mass) = agg_mass.get_mut(idx) {
                            *mass += prob;
                        }
                        active_union.insert(idx);
                    }
                } else {
                    for &(idx, _) in top_slice {
                        if let Some(mass) = agg_mass.get_mut(idx) {
                            *mass += 1.0;
                        }
                        active_union.insert(idx);
                    }
                }
            }
        }

        let mut union_vec: Vec<usize> = active_union.into_iter().collect();
        union_vec.sort_by(|&a, &b| {
            let mass_a = agg_mass.get(a).copied().unwrap_or(ZERO_LOGIT);
            let mass_b = agg_mass.get(b).copied().unwrap_or(ZERO_LOGIT);
            mass_b.total_cmp(&mass_a).then_with(|| a.cmp(&b))
        });
        union_vec
            .into_iter()
            .map(flm_common::ExpertId::new)
            .collect()
    }

    /// Discover all prerouter head owner layers present in a `SafeTensors` archive and load them.
    ///
    /// Skips dead `mlp.pregate.*` checkpoint tensors.
    ///
    /// # Errors
    /// Returns `Error::Tensor` if expected adapter weights are missing or malformed.
    pub fn load_all_from_adapter(
        adapter: &SafeTensors,
        mode: FeatureTopKMode,
    ) -> Result<HashMap<usize, Self>> {
        let mut discovered_layers = BTreeSet::new();
        for name in adapter.tensor_names() {
            if let Some(prefix) = name.strip_suffix(SUFFIX_LINEAR_INIT_WEIGHT) {
                for segment in prefix.split('.') {
                    if segment.bytes().all(|b| b.is_ascii_digit()) && !segment.is_empty() {
                        match segment.parse::<usize>() {
                            Ok(layer_idx) => {
                                discovered_layers.insert(layer_idx);
                            }
                            Err(err) => {
                                tracing::trace!(error = %err, segment, "Segment overflowed usize");
                            }
                        }
                    }
                }
            }
        }

        let mut heads = HashMap::with_capacity(discovered_layers.len());
        for layer in discovered_layers {
            if let Some(head) = Self::load_layer_from_safetensors(adapter, layer, mode)? {
                heads.insert(layer, head);
            }
        }

        Ok(heads)
    }

    /// Try loading a prerouter head for a specific layer from a checkpoint or adapter archive.
    ///
    /// Checks candidate prefixes: `layers.{layer}.`, `model.layers.{layer}.prerouter.`, and `model.layers.{layer}.`.
    /// If none contain `linear_init.weight`, returns `Ok(None)`.
    ///
    /// # Errors
    /// Returns `Error::Tensor` if weights are present but malformed.
    pub fn load_layer_from_safetensors(
        safetensors: &SafeTensors,
        layer: usize,
        mode: FeatureTopKMode,
    ) -> Result<Option<Self>> {
        let prefixes = [
            format!("layers.{layer}."),
            format!("model.layers.{layer}.prerouter."),
            format!("model.layers.{layer}."),
        ];

        let mut matched_prefix = None;
        for prefix in &prefixes {
            let candidate_name = format!("{prefix}linear_init.weight");
            if safetensors.desc(&candidate_name).is_some() {
                matched_prefix = Some(prefix.clone());
                break;
            }
        }

        let Some(prefix) = matched_prefix else {
            return Ok(None);
        };

        let init_name = format!("{prefix}linear_init.weight");
        let init_desc = safetensors.desc(&init_name).ok_or_else(|| {
            flm_common::Error::Tensor(format!("Missing descriptor for {init_name}"))
        })?;
        let (num_experts, feat_dim) = match init_desc.shape.as_slice() {
            &[out_f, in_f] => (out_f, in_f),
            other => {
                return Err(flm_common::Error::Tensor(format!(
                    "Expected 2D shape [num_experts, feat_dim] for {init_name}, got {other:?}"
                )));
            }
        };
        let init_bytes = safetensors.tensor_bytes(&init_name)?;
        let init_weights =
            decode_f16_adapter_weights(&init_bytes, &init_name, num_experts * feat_dim)?;

        let fc1_name = format!("{prefix}fc1.weight");
        let fc1_desc = safetensors.desc(&fc1_name).ok_or_else(|| {
            flm_common::Error::Tensor(format!("Missing descriptor for {fc1_name}"))
        })?;
        let (hidden_dim, fc1_in_dim) = match fc1_desc.shape.as_slice() {
            &[h_dim, in_f] => (h_dim, in_f),
            other => {
                return Err(flm_common::Error::Tensor(format!(
                    "Expected 2D shape [hidden_dim, feat_dim] for {fc1_name}, got {other:?}"
                )));
            }
        };
        if fc1_in_dim != feat_dim {
            return Err(flm_common::Error::Tensor(format!(
                "Prerouter {fc1_name} in_features ({fc1_in_dim}) != {init_name} feat_dim ({feat_dim})"
            )));
        }
        let fc1_bytes = safetensors.tensor_bytes(&fc1_name)?;
        let fc1_weights = decode_f16_adapter_weights(&fc1_bytes, &fc1_name, hidden_dim * feat_dim)?;

        let fc2_name = format!("{prefix}fc2.weight");
        let fc2_desc = safetensors.desc(&fc2_name).ok_or_else(|| {
            flm_common::Error::Tensor(format!("Missing descriptor for {fc2_name}"))
        })?;
        let (fc2_out_dim, fc2_in_dim) = match fc2_desc.shape.as_slice() {
            &[out_f, in_f] => (out_f, in_f),
            other => {
                return Err(flm_common::Error::Tensor(format!(
                    "Expected 2D shape [num_experts, hidden_dim] for {fc2_name}, got {other:?}"
                )));
            }
        };
        if fc2_out_dim != num_experts || fc2_in_dim != hidden_dim {
            return Err(flm_common::Error::Tensor(format!(
                "Prerouter {fc2_name} shape [{fc2_out_dim}, {fc2_in_dim}] mismatches expected [{num_experts}, {hidden_dim}]"
            )));
        }
        let fc2_bytes = safetensors.tensor_bytes(&fc2_name)?;
        let fc2_weights =
            decode_f16_adapter_weights(&fc2_bytes, &fc2_name, num_experts * hidden_dim)?;

        let linear_init = Linear::new(feat_dim, num_experts, init_weights, None);
        let fc1 = Linear::new(feat_dim, hidden_dim, fc1_weights, None);
        let fc2 = Linear::new(hidden_dim, num_experts, fc2_weights, None);

        Ok(Some(Self::new(layer, linear_init, fc1, fc2, mode)))
    }
}

/// A stacked collection of prerouter heads evaluated in a single batched dispatch.
#[derive(Debug, Clone)]
pub struct BatchedPrerouter {
    /// Owner layers in ascending order (e.g. `[7, 8, ..., 22]` or `[6, 7, ..., 38]`).
    pub owner_layers: Vec<usize>,
    /// Feature input dimension (`hidden_size + 2 * num_experts`).
    pub feat_dim: usize,
    /// Hidden dimension (`512`).
    pub hidden_dim: usize,
    /// Prediction output dimension (`num_experts`).
    pub num_experts: usize,
    /// Stacked `linear_init` weights `[N, num_experts, feat_dim]`.
    pub linear_init: Vec<f32>,
    /// Stacked fc1 weights `[N, hidden_dim, feat_dim]`.
    pub fc1: Vec<f32>,
    /// Stacked fc2 weights `[N, num_experts, hidden_dim]`.
    pub fc2: Vec<f32>,
}

impl BatchedPrerouter {
    /// Construct a `BatchedPrerouter` from a map of layer to `PrerouterHead`.
    #[must_use]
    /// # Panics
    /// Panics if mismatch.
    pub fn from_heads_map(heads_map: &HashMap<usize, PrerouterHead>) -> Self {
        Self::from_head_refs(heads_map.iter().map(|(&layer, head)| (layer, head)))
    }

    /// Construct a `BatchedPrerouter` from borrowed `(layer, &PrerouterHead)` pairs without cloning heads.
    ///
    /// # Panics
    /// Panics if head dimensions mismatch across layers.
    #[must_use]
    pub fn from_head_refs<'a>(heads: impl IntoIterator<Item = (usize, &'a PrerouterHead)>) -> Self {
        let mut pairs: Vec<(usize, &'a PrerouterHead)> = heads.into_iter().collect();
        pairs.sort_unstable_by_key(|&(layer, _)| layer);

        let num_heads = pairs.len();
        let (feat_dim, hidden_dim, num_experts) = pairs.first().map_or(
            (PREROUTER_FEAT_DIM, PREROUTER_HIDDEN_DIM, NUM_EXPERTS),
            |&(_, h)| (h.feat_dim, h.hidden_dim, h.num_experts),
        );

        let mut owner_layers = Vec::with_capacity(num_heads);
        let mut linear_init = Vec::with_capacity(num_heads * num_experts * feat_dim);
        let mut fc1 = Vec::with_capacity(num_heads * hidden_dim * feat_dim);
        let mut fc2 = Vec::with_capacity(num_heads * num_experts * hidden_dim);

        for (layer, head) in pairs {
            assert_eq!(head.feat_dim, feat_dim);
            assert_eq!(head.hidden_dim, hidden_dim);
            assert_eq!(head.num_experts, num_experts);
            owner_layers.push(layer);
            linear_init.extend_from_slice(&head.linear_init.weight);
            fc1.extend_from_slice(&head.fc1.weight);
            fc2.extend_from_slice(&head.fc2.weight);
        }

        Self {
            owner_layers,
            feat_dim,
            hidden_dim,
            num_experts,
            linear_init,
            fc1,
            fc2,
        }
    }

    /// Number of stacked prerouter heads.
    #[must_use]
    pub const fn num_heads(&self) -> usize {
        self.owner_layers.len()
    }

    /// Batched forward pass on CPU evaluating all heads simultaneously.
    ///
    /// # Panics
    /// Panics if input slices do not match `[num_heads * feat_dim]` or `[num_heads * num_experts]`.
    pub fn forward(&self, stacked_feats: &[f32], out_logits: &mut [f32]) {
        let num_heads = self.num_heads();
        let mut inputs = flm_ops::kernels::prerouter::PrerouterBatchedCpuInputs {
            in_feats: stacked_feats,
            w_init: &self.linear_init,
            w_fc1: &self.fc1,
            w_fc2: &self.fc2,
            feat_dim: self.feat_dim,
            hidden_dim: self.hidden_dim,
            num_experts: self.num_experts,
            batch_size: num_heads,
            out_logits,
        };
        flm_ops::kernels::prerouter::prerouter_batched_cpu(&mut inputs);
    }
}

pub mod cascade;
pub mod quantized;

pub use cascade::{
    CASCADE_BF16_ELEMENT_BYTES, CASCADE_DEFAULT_HIDDEN_DIM, CASCADE_DEFAULT_NUM_EXPERTS,
    CASCADE_END_LAYER, CASCADE_M_EARLY_TOP_K, CASCADE_NUM_LAYERS, CASCADE_START_LAYER,
    CASCADE_TOTAL_WEIGHT_BYTES, COVERED_LAYER_ENTROPY_WEIGHT, COVERED_NUM_LAYERS,
    CascadeLookaheadSchedule, DEFAULT_CASCADE_PROBE_VAL, DEFAULT_CASCADE_RMS_EPS,
    DEFAULT_TOTAL_MOE_LAYERS, EARLY_LAYER_ENTROPY_WEIGHT, EntropyWeightedQuotaPlan,
    LayerLookaheadCandidates, MAX_COVERED_QUOTA_MULTIPLIER, MAX_EARLY_QUOTA_MULTIPLIER,
    MIN_COVERED_QUOTA_MULTIPLIER, MIN_EARLY_QUOTA_MULTIPLIER, ResidualGateCascade,
    ResidualGateLayerWeights, compute_entropy_weighted_slot_quotas,
};
pub use quantized::{
    BF16_BYTES_PER_ELEMENT, DeviceBatchedPrerouter, DevicePrerouterWeights,
    EDGE0_EXPERT_SLOT_BYTES, HeadWeightBindings, NUM_PREROUTER_HEADS_EDGE0_8B,
    PREROUTER_QUANT_GROUP_SIZE, PrerouterInputBuffer, QuantizedPrerouterHead,
    QuantizedPrerouterProjection, ZeroPointFormat, assemble_prerouter_input_on_gpu,
};

fn decode_f16_adapter_weights(bytes: &[u8], name: &str, expected_len: usize) -> Result<Vec<f32>> {
    if !bytes.len().is_multiple_of(2) {
        return Err(flm_common::Error::Tensor(format!(
            "Tensor {name} byte length {} is not a multiple of 2 for f16",
            bytes.len()
        )));
    }
    let num_elements = bytes.len() >> 1;
    if num_elements != expected_len {
        return Err(flm_common::Error::Tensor(format!(
            "Tensor {name} element count {num_elements} does not match expected {expected_len}"
        )));
    }
    let weights = match bytemuck::try_cast_slice::<u8, half::f16>(bytes) {
        Ok(s) => s.iter().map(|&v| f32::from(v)).collect(),
        Err(err) => {
            tracing::trace!("bytemuck cast failed: {err}");
            let mut w = Vec::with_capacity(num_elements);
            for &chunk in bytes.as_chunks::<2>().0 {
                w.push(f32::from(half::f16::from_le_bytes(chunk)));
            }
            w
        }
    };
    Ok(weights)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dynamic_35b_prerouter_head_and_adapter_loading() {
        let hidden_size = 2048;
        let num_experts = 256;
        let feat_dim = hidden_size + 2 * num_experts; // 2560
        let hidden_dim = 512;

        let linear_init = Linear::new(
            feat_dim,
            num_experts,
            vec![0.01; num_experts * feat_dim],
            None,
        );
        let fc1 = Linear::new(
            feat_dim,
            hidden_dim,
            vec![0.01; hidden_dim * feat_dim],
            None,
        );
        let fc2 = Linear::new(
            hidden_dim,
            num_experts,
            vec![0.01; num_experts * hidden_dim],
            None,
        );

        let head6 = PrerouterHead::new(
            6,
            linear_init.clone(),
            fc1.clone(),
            fc2.clone(),
            FeatureTopKMode::Executed,
        );
        assert_eq!(head6.feat_dim, 2560);
        assert_eq!(head6.num_experts, 256);
        assert_eq!(head6.hidden_dim, 512);

        let h = vec![0.5f32; hidden_size];
        let feats = head6.build_head_features(&h, Some(&[3, 255]), Some(&[0, 128]));
        assert_eq!(feats.len(), 2560);
        assert!((feats[hidden_size + 3] - 1.0).abs() < f32::EPSILON);
        assert!((feats[hidden_size + 255] - 1.0).abs() < f32::EPSILON);
        assert!((feats[hidden_size + 256] - 1.0).abs() < f32::EPSILON);
        assert!((feats[hidden_size + 256 + 128] - 1.0).abs() < f32::EPSILON);

        let mut logits = vec![0.0f32; num_experts];
        let mut scratch = head6.new_scratch();
        head6.forward_into(&feats, &mut logits, &mut scratch);
        assert!(logits.iter().all(|v| v.is_finite()));

        let head38 = PrerouterHead::new(38, linear_init, fc1, fc2, FeatureTopKMode::Executed);
        let mut map = HashMap::new();
        map.insert(6, head6);
        map.insert(38, head38);

        let batched = BatchedPrerouter::from_heads_map(&map);
        assert_eq!(batched.owner_layers, vec![6, 38]);
        assert_eq!(batched.feat_dim, 2560);
        assert_eq!(batched.num_experts, 256);
        assert_eq!(batched.hidden_dim, 512);
    }
}

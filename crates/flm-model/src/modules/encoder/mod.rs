//! Bidirectional Encoder & Cross-Encoder Reranker execution primitives (`L137.G.1`).
//!
//! Provides:
//! - [`AttentionMaskMode`] (`Causal` vs `Bidirectional` / `causal = false`)
//! - [`PoolingMode`] (`Cls`, `Mean`, `Last`) and [`pool_and_normalize`] (`L2` unit normalization)
//! - [`SequenceClassifierHead`] (`classifier.weight`, `classifier.bias`, and optional `dense` pooler)
//! - [`BidirectionalEncoderConfig`], [`BidirectionalEncoderLayer`], and [`BidirectionalEncoderModel`]
//!   supporting `bert`, `modern-bert`, `nomic-bert`, `nomic-bert-moe`, `jina-bert-v2`,
//!   `jina-bert-v3`, `eurobert`, `neo-bert`, `gemma-embedding`, `llama-embed`, and `t5encoder`.

use std::collections::HashMap;

use flm_common::{ActKind, ArchId, Error, ModelSpec, NormKind, Result};

use crate::modules::dim_to_f32_checked;

/// Numerical floor for `L2` normalization to avoid division by zero on zero vectors.
pub const ENCODER_L2_NORM_EPS: f32 = 1e-12;

/// Attention masking mode distinguishing autoregressive decoders (`causal = true`) from
/// bidirectional encoders and cross-encoder rerankers (`causal = false`, `L137.G.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AttentionMaskMode {
    /// Lower-triangular causal mask (`key_pos <= query_pos`).
    Causal,
    /// Full bidirectional encoder mask (`causal = false`: every unmasked token attends to every unmasked token).
    Bidirectional,
}

impl AttentionMaskMode {
    /// Construct [`AttentionMaskMode`] from a boolean `causal` flag (`false` -> [`Self::Bidirectional`]).
    #[must_use]
    pub const fn from_causal_flag(causal: bool) -> Self {
        if causal {
            Self::Causal
        } else {
            Self::Bidirectional
        }
    }

    /// Returns `true` if this mask is causal (`key_pos <= query_pos`).
    #[must_use]
    pub const fn is_causal(self) -> bool {
        matches!(self, Self::Causal)
    }

    /// Returns `true` if this mask is bidirectional (`causal = false`).
    #[must_use]
    pub const fn is_bidirectional(self) -> bool {
        matches!(self, Self::Bidirectional)
    }

    /// Returns `true` if query token `query_pos` is permitted to attend to key token `key_pos`
    /// given an optional boolean padding mask (`true` = active token, `false` = padding token).
    #[must_use]
    pub fn allows_attention(
        self,
        query_pos: usize,
        key_pos: usize,
        attention_mask: Option<&[bool]>,
    ) -> bool {
        if let Some(mask) = attention_mask {
            let q_active = mask.get(query_pos).copied().is_some_and(|b| b);
            let k_active = mask.get(key_pos).copied().is_some_and(|b| b);
            if !q_active || !k_active {
                return false;
            }
        }
        match self {
            Self::Causal => key_pos <= query_pos,
            Self::Bidirectional => true,
        }
    }
}

/// Sequence pooling strategy for encoder embeddings and rerankers (`L137.G.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PoolingMode {
    /// Select the first active token's representation (`[CLS]` / `<bos>`, index `0`).
    Cls,
    /// Arithmetic mean of all active (unpadded) token representations.
    Mean,
    /// Select the last active (unpadded) token's representation (`[EOS]` / decoder-style embedding).
    Last,
}

impl PoolingMode {
    /// Parse a pooling mode identifier from configuration metadata (`"cls"`, `"mean"`, `"last"`).
    #[must_use]
    pub const fn from_str_tag(tag: &str) -> Option<Self> {
        if tag.eq_ignore_ascii_case("cls") || tag.eq_ignore_ascii_case("first") {
            Some(Self::Cls)
        } else if tag.eq_ignore_ascii_case("mean") || tag.eq_ignore_ascii_case("avg") {
            Some(Self::Mean)
        } else if tag.eq_ignore_ascii_case("last") || tag.eq_ignore_ascii_case("eos") {
            Some(Self::Last)
        } else {
            None
        }
    }

    /// Canonical string identifier for this pooling mode.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cls => "cls",
            Self::Mean => "mean",
            Self::Last => "last",
        }
    }
}

/// Pool token-level hidden states `[seq_len, hidden_size]` into a single `[hidden_size]` vector
/// according to [`PoolingMode`] and optionally apply `L2` unit normalization (`L137.G.1`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] if `seq_len == 0`, `hidden_size == 0`,
/// `hidden_states.len() != seq_len * hidden_size`, or `attention_mask` length does not match `seq_len`.
pub fn pool_and_normalize(
    hidden_states: &[f32],
    seq_len: usize,
    hidden_size: usize,
    attention_mask: Option<&[bool]>,
    mode: PoolingMode,
    l2_normalize: bool,
) -> Result<Vec<f32>> {
    if seq_len == 0 || hidden_size == 0 {
        return Err(Error::InvalidShape(format!(
            "pool_and_normalize requires non-zero seq_len ({seq_len}) and hidden_size ({hidden_size})"
        )));
    }
    let expected_len = seq_len.saturating_mul(hidden_size);
    if hidden_states.len() != expected_len {
        return Err(Error::InvalidShape(format!(
            "pool_and_normalize hidden_states length ({}) != seq_len ({seq_len}) * hidden_size ({hidden_size})",
            hidden_states.len()
        )));
    }
    if let Some(mask) = attention_mask
        && mask.len() != seq_len
    {
        return Err(Error::InvalidShape(format!(
            "pool_and_normalize attention_mask length ({}) != seq_len ({seq_len})",
            mask.len()
        )));
    }

    let is_active = |tok_idx: usize| -> bool {
        attention_mask.is_none_or(|m| m.get(tok_idx).copied().is_some_and(|b| b))
    };

    let mut pooled = vec![0.0_f32; hidden_size];
    match mode {
        PoolingMode::Cls => {
            let cls_idx = match (0..seq_len).find(|&i| is_active(i)).as_ref() {
                Some(&val) => val,
                None => 0,
            };
            let start = cls_idx.saturating_mul(hidden_size);
            if let Some(src) = hidden_states.get(start..start.saturating_add(hidden_size)) {
                pooled.copy_from_slice(src);
            }
        }
        PoolingMode::Mean => {
            let mut active_count = 0usize;
            for tok_idx in 0..seq_len {
                if !is_active(tok_idx) {
                    continue;
                }
                let start = tok_idx.saturating_mul(hidden_size);
                if let Some(row) = hidden_states.get(start..start.saturating_add(hidden_size)) {
                    for (dst, &val) in pooled.iter_mut().zip(row.iter()) {
                        *dst += val;
                    }
                    active_count += 1;
                }
            }
            if active_count == 0 {
                if let Some(first_row) = hidden_states.get(0..hidden_size) {
                    pooled.copy_from_slice(first_row);
                }
            } else {
                let inv_count = 1.0_f32 / dim_to_f32_checked(active_count);
                for v in &mut pooled {
                    *v *= inv_count;
                }
            }
        }
        PoolingMode::Last => {
            let last_idx = (0..seq_len)
                .rev()
                .find(|&i| is_active(i))
                .unwrap_or_else(|| seq_len.saturating_sub(1));
            let start = last_idx.saturating_mul(hidden_size);
            if let Some(src) = hidden_states.get(start..start.saturating_add(hidden_size)) {
                pooled.copy_from_slice(src);
            }
        }
    }

    if l2_normalize {
        let norm_sq: f32 = pooled.iter().map(|&v| v * v).sum();
        let inv_norm = 1.0_f32 / norm_sq.sqrt().max(ENCODER_L2_NORM_EPS);
        for v in &mut pooled {
            *v *= inv_norm;
        }
    }

    Ok(pooled)
}

/// Optional cross-encoder sequence classification head (`classifier.weight`, `classifier.bias`,
/// and optional pre-classifier `dense.weight` / `dense.bias` with $\tanh$ activation, `L137.G.1`).
#[derive(Debug, Clone)]
pub struct SequenceClassifierHead {
    /// Input feature dimension (`hidden_size`).
    pub hidden_size: usize,
    /// Number of output classes (`1` for single-logit rerankers, `2` for binary NLI/rerankers, etc.).
    pub num_labels: usize,
    /// Optional pre-classifier dense projection weight `[hidden_size, hidden_size]`.
    pub dense_weight: Option<Vec<f32>>,
    /// Optional pre-classifier dense projection bias `[hidden_size]`.
    pub dense_bias: Option<Vec<f32>>,
    /// Classifier linear projection weight `[num_labels, hidden_size]` (`classifier.weight`).
    pub weight: Vec<f32>,
    /// Classifier linear projection bias `[num_labels]` (`classifier.bias`).
    pub bias: Vec<f32>,
}

impl SequenceClassifierHead {
    /// Create a new [`SequenceClassifierHead`] with validated dimensions.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `weight` or `bias` lengths do not match `num_labels * hidden_size` / `num_labels`.
    pub fn new(
        hidden_size: usize,
        num_labels: usize,
        weight: Vec<f32>,
        bias: Vec<f32>,
    ) -> Result<Self> {
        if hidden_size == 0 || num_labels == 0 {
            return Err(Error::InvalidShape(format!(
                "SequenceClassifierHead requires non-zero hidden_size ({hidden_size}) and num_labels ({num_labels})"
            )));
        }
        if weight.len() != num_labels.saturating_mul(hidden_size) {
            return Err(Error::InvalidShape(format!(
                "classifier.weight length ({}) != num_labels ({num_labels}) * hidden_size ({hidden_size})",
                weight.len()
            )));
        }
        if bias.len() != num_labels {
            return Err(Error::InvalidShape(format!(
                "classifier.bias length ({}) != num_labels ({num_labels})",
                bias.len()
            )));
        }
        Ok(Self {
            hidden_size,
            num_labels,
            dense_weight: None,
            dense_bias: None,
            weight,
            bias,
        })
    }

    /// Attach a pre-classifier dense pooler (`[hidden_size, hidden_size]` + bias with $\tanh$).
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `dense_weight` or `dense_bias` dimensions mismatch.
    pub fn with_dense_pooler(
        mut self,
        dense_weight: Vec<f32>,
        dense_bias: Vec<f32>,
    ) -> Result<Self> {
        if dense_weight.len() != self.hidden_size.saturating_mul(self.hidden_size) {
            return Err(Error::InvalidShape(format!(
                "classifier dense_weight length ({}) != hidden_size^2 ({})",
                dense_weight.len(),
                self.hidden_size.saturating_mul(self.hidden_size)
            )));
        }
        if dense_bias.len() != self.hidden_size {
            return Err(Error::InvalidShape(format!(
                "classifier dense_bias length ({}) != hidden_size ({})",
                dense_bias.len(),
                self.hidden_size
            )));
        }
        self.dense_weight = Some(dense_weight);
        self.dense_bias = Some(dense_bias);
        Ok(self)
    }

    /// Resolve a [`SequenceClassifierHead`] from a checkpoint tensor map (`classifier.weight` /
    /// `classifier.bias` or `score.weight` / `head.weight`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if a found classifier tensor has incompatible dimensions.
    pub fn from_named_tensors<S: std::hash::BuildHasher>(
        hidden_size: usize,
        num_labels: usize,
        tensors: &HashMap<String, Vec<f32>, S>,
    ) -> Result<Option<Self>> {
        let weight_keys = [
            "classifier.weight",
            "classifier.out_proj.weight",
            "score.weight",
            "head.weight",
        ];
        let bias_keys = [
            "classifier.bias",
            "classifier.out_proj.bias",
            "score.bias",
            "head.bias",
        ];

        let Some(weight) = weight_keys.iter().find_map(|k| tensors.get(*k)).cloned() else {
            return Ok(None);
        };
        let bias = bias_keys
            .iter()
            .find_map(|k| tensors.get(*k))
            .cloned()
            .unwrap_or_else(|| vec![0.0_f32; num_labels]);
        let mut head = Self::new(hidden_size, num_labels, weight, bias)?;

        let pooler_weight_keys = [
            "bert.pooler.dense.weight",
            "roberta.pooler.dense.weight",
            "pooler.dense.weight",
            "classifier.dense.weight",
            "head.dense.weight",
        ];
        let pooler_bias_keys = [
            "bert.pooler.dense.bias",
            "roberta.pooler.dense.bias",
            "pooler.dense.bias",
            "classifier.dense.bias",
            "head.dense.bias",
        ];
        if let Some(dw) = pooler_weight_keys
            .iter()
            .find_map(|k| tensors.get(*k))
            .cloned()
        {
            let db = pooler_bias_keys
                .iter()
                .find_map(|k| tensors.get(*k))
                .cloned()
                .unwrap_or_else(|| vec![0.0_f32; hidden_size]);
            head = head.with_dense_pooler(dw, db)?;
        }
        Ok(Some(head))
    }

    /// Evaluate the classification head on a pooled `[hidden_size]` representation, returning
    /// `[num_labels]` logits.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `pooled.len() != self.hidden_size`.
    pub fn forward(&self, pooled: &[f32]) -> Result<Vec<f32>> {
        if pooled.len() != self.hidden_size {
            return Err(Error::InvalidShape(format!(
                "SequenceClassifierHead::forward input length ({}) != hidden_size ({})",
                pooled.len(),
                self.hidden_size
            )));
        }
        let features: Vec<f32> =
            if let (Some(dw), Some(db)) = (&self.dense_weight, &self.dense_bias) {
                dw.chunks_exact(self.hidden_size)
                    .zip(db.iter())
                    .map(|(row, &b)| {
                        (row.iter()
                            .zip(pooled.iter())
                            .map(|(&w, &x)| w * x)
                            .sum::<f32>()
                            + b)
                            .tanh()
                    })
                    .collect()
            } else {
                pooled.to_vec()
            };
        Ok(self
            .weight
            .chunks_exact(self.hidden_size)
            .zip(self.bias.iter())
            .map(|(row, &b)| {
                row.iter()
                    .zip(features.iter())
                    .map(|(&w, &x)| w * x)
                    .sum::<f32>()
                    + b
            })
            .collect())
    }

    /// Compute a scalar cross-encoder relevance score from a pooled `[hidden_size]` vector.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `pooled.len() != self.hidden_size`.
    pub fn score_relevance(&self, pooled: &[f32]) -> Result<f32> {
        let logits = self.forward(pooled)?;
        if logits.len() == 2 {
            Ok((match logits.get(1) {
                Some(&val) => val,
                None => 0.0,
            }) - (match logits.first() {
                Some(&val) => val,
                None => 0.0,
            }))
        } else {
            Ok(match logits.first() {
                Some(&val) => val,
                None => 0.0,
            })
        }
    }
}

/// Execution configuration for a bidirectional encoder or cross-encoder reranker (`L137.G.1`).
#[derive(Debug, Clone)]
pub struct BidirectionalEncoderConfig {
    /// Architecture identifier (`bert`, `modern-bert`, `nomic-bert`, `jina-bert-v2`, `gemma-embedding`, etc.).
    pub arch: ArchId,
    /// Hidden dimension ($d_{\text{model}}$).
    pub hidden_size: usize,
    /// Number of transformer encoder layers.
    pub num_hidden_layers: usize,
    /// Number of query attention heads.
    pub num_attention_heads: usize,
    /// Number of key/value attention heads.
    pub num_key_value_heads: usize,
    /// Intermediate MLP dimension.
    pub intermediate_size: usize,
    /// Vocabulary size.
    pub vocab_size: usize,
    /// Maximum sequence length.
    pub max_position_embeddings: usize,
    /// Layer/RMS normalization epsilon.
    pub norm_eps: f32,
    /// Normalization variant (`LayerNorm`, `RmsNorm`, `GemmaRmsNorm`).
    pub norm_kind: NormKind,
    /// MLP activation function.
    pub act_kind: ActKind,
    /// Attention mask mode (`AttentionMaskMode::Bidirectional` by default, i.e., `causal = false`).
    pub mask_mode: AttentionMaskMode,
    /// Default pooling strategy (`Cls`, `Mean`, `Last`).
    pub default_pooling: PoolingMode,
    /// Whether embeddings are $L_2$-normalized by default.
    pub l2_normalize: bool,
    /// Number of classification labels (`0` when no sequence classification head is configured).
    pub num_labels: usize,
}

/// Single transformer layer for a [`BidirectionalEncoderModel`].
#[derive(Debug, Clone)]
pub struct BidirectionalEncoderLayer {
    /// Pre-attention normalization weight `[hidden_size]`.
    pub input_norm_weight: Vec<f32>,
    /// Pre-attention normalization bias `[hidden_size]` (used when `NormKind::LayerNorm`).
    pub input_norm_bias: Vec<f32>,
    /// Query projection weight `[num_heads * head_dim, hidden_size]`.
    pub q_proj: Vec<f32>,
    /// Key projection weight `[num_kv_heads * head_dim, hidden_size]`.
    pub k_proj: Vec<f32>,
    /// Value projection weight `[num_kv_heads * head_dim, hidden_size]`.
    pub v_proj: Vec<f32>,
    /// Output projection weight `[hidden_size, num_heads * head_dim]`.
    pub o_proj: Vec<f32>,
    /// Post-attention normalization weight `[hidden_size]`.
    pub post_attn_norm_weight: Vec<f32>,
    /// Post-attention normalization bias `[hidden_size]`.
    pub post_attn_norm_bias: Vec<f32>,
    /// MLP up/fc1 projection weight `[intermediate_size, hidden_size]`.
    pub mlp_up_proj: Vec<f32>,
    /// Optional MLP gate projection weight `[intermediate_size, hidden_size]` (for SwiGLU/GeGLU encoders).
    pub mlp_gate_proj: Option<Vec<f32>>,
    /// MLP down/fc2 projection weight `[hidden_size, intermediate_size]`.
    pub mlp_down_proj: Vec<f32>,
}

/// Executable bidirectional encoder & cross-encoder reranker model (`L137.G.1`, `L168.A.4`).
#[derive(Debug, Clone)]
pub struct BidirectionalEncoderModel {
    /// Encoder configuration (`causal = false` / [`AttentionMaskMode::Bidirectional`], pooling, norms).
    pub config: BidirectionalEncoderConfig,
    /// Token embedding matrix `[vocab_size, hidden_size]`.
    pub token_embeddings: Vec<f32>,
    /// Optional learned position embedding matrix `[max_position_embeddings, hidden_size]`.
    pub position_embeddings: Option<Vec<f32>>,
    /// Transformer encoder layers.
    pub layers: Vec<BidirectionalEncoderLayer>,
    /// Final layer normalization weight `[hidden_size]`.
    pub final_norm_weight: Vec<f32>,
    /// Final layer normalization bias `[hidden_size]`.
    pub final_norm_bias: Vec<f32>,
    /// Optional cross-encoder sequence classification head (`classifier.weight`, `classifier.bias`).
    pub classifier: Option<SequenceClassifierHead>,
}

fn apply_norm_row(x: &[f32], weight: &[f32], bias: &[f32], eps: f32, kind: NormKind) -> Vec<f32> {
    let n = dim_to_f32_checked(x.len().max(1));
    match kind {
        NormKind::LayerNorm => {
            let mean: f32 = x.iter().sum::<f32>() / n;
            let var: f32 = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / n;
            let inv_std = 1.0_f32 / (var + eps).sqrt();
            x.iter()
                .zip(weight.iter().zip(bias.iter()))
                .map(|(&v, (&w, &b))| (v - mean) * inv_std * w + b)
                .collect()
        }
        NormKind::RmsNorm => {
            let inv_rms = 1.0_f32 / (x.iter().map(|&v| v * v).sum::<f32>() / n + eps).sqrt();
            x.iter()
                .zip(weight.iter())
                .map(|(&v, &w)| v * inv_rms * w)
                .collect()
        }
        NormKind::GemmaRmsNorm => {
            let inv_rms = 1.0_f32 / (x.iter().map(|&v| v * v).sum::<f32>() / n + eps).sqrt();
            x.iter()
                .zip(weight.iter())
                .map(|(&v, &w)| v * inv_rms * (1.0 + w))
                .collect()
        }
    }
}

fn matvec_f32(weight: &[f32], out_dim: usize, in_dim: usize, x: &[f32]) -> Vec<f32> {
    weight
        .chunks_exact(in_dim)
        .take(out_dim)
        .map(|row| row.iter().zip(x.iter()).map(|(&w, &v)| w * v).sum())
        .collect()
}

fn activate_scalar(x: f32, act: ActKind) -> f32 {
    match act {
        ActKind::Silu | ActKind::Swiglu => x / (1.0 + (-x).exp()),
        ActKind::Gelu | ActKind::GeluTanh => {
            0.5_f32 * x * (1.0_f32 + (0.797_884_6_f32 * (x + 0.044_715_f32 * x * x * x)).tanh())
        }
        ActKind::SquaredRelu => x.max(0.0).powi(2),
    }
}

fn deterministic_weight_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let denom = f32::from(u16::MAX);
    let mut out = Vec::with_capacity(len);
    for idx in 0..len {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(0x1405_7B7E_F767_814F ^ (idx as u64));
        let top16 = match u16::try_from(state >> 48).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        };
        let u = f32::from(top16) / denom;
        out.push((u * 2.0 - 1.0) * scale);
    }
    out
}

fn find_encoder_st_tensor(
    st: &flm_safetensors::SafeTensors,
    candidates: &[String],
    expected_len: usize,
) -> Result<Option<Vec<f32>>> {
    for name in candidates {
        if st.desc(name).is_some() {
            let vals = crate::loader::tensors::load_tensor_as_f32(st, name)?;
            if vals.len() != expected_len {
                return Err(Error::InvalidShape(format!(
                    "Encoder safetensors tensor '{name}' has {} elements, expected {expected_len}",
                    vals.len()
                )));
            }
            return Ok(Some(vals));
        }
    }
    Ok(None)
}

fn require_encoder_st_tensor(
    st: &flm_safetensors::SafeTensors,
    candidates: &[String],
    expected_len: usize,
) -> Result<Vec<f32>> {
    if let Some(vals) = find_encoder_st_tensor(st, candidates, expected_len)? {
        return Ok(vals);
    }
    let primary = candidates
        .first()
        .cloned()
        .unwrap_or_else(|| "encoder.weight".to_owned());
    Err(Error::MissingTensor(primary))
}

fn build_encoder_config_from_spec(
    spec: &ModelSpec,
    default_pooling: PoolingMode,
    l2_normalize: bool,
    num_labels: usize,
    causal: bool,
) -> Result<BidirectionalEncoderConfig> {
    let hidden_size = spec.dims.hidden_size;
    let num_hidden_layers = spec.dims.num_hidden_layers;
    let vocab_size = spec.dims.vocab_size;
    if hidden_size == 0 || num_hidden_layers == 0 || vocab_size == 0 {
        return Err(Error::InvalidShape(
            "BidirectionalEncoderModel requires non-zero hidden_size, num_hidden_layers, and vocab_size"
                .to_owned(),
        ));
    }
    let (num_attention_heads, num_key_value_heads) = match spec.attn_cfgs.first() {
        Some(flm_common::AttentionSpec::Gqa(gqa)) => (gqa.q_heads.get(), gqa.kv_heads.get()),
        _ => (4, 4),
    };
    let (intermediate_size, act_kind) = match spec.mlp_cfgs.first() {
        Some(flm_common::MlpSpec::Dense(d)) => (d.intermediate, d.act),
        Some(flm_common::MlpSpec::Moe(m)) => (m.intermediate, m.act),
        None => (hidden_size * 4, ActKind::Gelu),
    };
    let norm_eps = half::bf16::from_f64(spec.norm.eps).to_f32().max(1e-12);
    Ok(BidirectionalEncoderConfig {
        arch: spec.arch,
        hidden_size,
        num_hidden_layers,
        num_attention_heads,
        num_key_value_heads,
        intermediate_size,
        vocab_size,
        max_position_embeddings: spec.dims.max_position_embeddings,
        norm_eps,
        norm_kind: spec.norm.kind,
        act_kind,
        mask_mode: AttentionMaskMode::from_causal_flag(causal),
        default_pooling,
        l2_normalize,
        num_labels,
    })
}

fn find_layer_st_tensor(
    st: &flm_safetensors::SafeTensors,
    l: usize,
    suffixes: &[&str],
    expected_len: usize,
) -> Result<Option<Vec<f32>>> {
    let candidates: Vec<String> = suffixes
        .iter()
        .flat_map(|s| {
            [
                format!("encoder.layer.{l}.{s}"),
                format!("bert.encoder.layer.{l}.{s}"),
                format!("model.layers.{l}.{s}"),
                format!("layers.{l}.{s}"),
            ]
        })
        .collect();
    find_encoder_st_tensor(st, &candidates, expected_len)
}

fn require_layer_st_tensor(
    st: &flm_safetensors::SafeTensors,
    l: usize,
    suffixes: &[&str],
    expected_len: usize,
) -> Result<Vec<f32>> {
    if let Some(vals) = find_layer_st_tensor(st, l, suffixes, expected_len)? {
        return Ok(vals);
    }
    let primary = suffixes.first().copied().unwrap_or("weight");
    Err(Error::MissingTensor(format!("encoder.layer.{l}.{primary}")))
}

fn load_encoder_layer_from_st(
    st: &flm_safetensors::SafeTensors,
    l: usize,
    cfg: &BidirectionalEncoderConfig,
) -> Result<BidirectionalEncoderLayer> {
    let hidden = cfg.hidden_size;
    let head_dim = hidden.div_euclid(cfg.num_attention_heads.max(1)).max(1);
    let q_dim = cfg.num_attention_heads * head_dim;
    let kv_dim = cfg.num_key_value_heads * head_dim;
    let inter = cfg.intermediate_size;

    let q_proj = require_layer_st_tensor(
        st,
        l,
        &[
            "attention.self.query.weight",
            "self_attn.q_proj.weight",
            "attn.q_proj.weight",
        ],
        q_dim * hidden,
    )?;
    let k_proj = require_layer_st_tensor(
        st,
        l,
        &[
            "attention.self.key.weight",
            "self_attn.k_proj.weight",
            "attn.k_proj.weight",
        ],
        kv_dim * hidden,
    )?;
    let v_proj = require_layer_st_tensor(
        st,
        l,
        &[
            "attention.self.value.weight",
            "self_attn.v_proj.weight",
            "attn.v_proj.weight",
        ],
        kv_dim * hidden,
    )?;
    let o_proj = require_layer_st_tensor(
        st,
        l,
        &[
            "attention.output.dense.weight",
            "self_attn.o_proj.weight",
            "attn.o_proj.weight",
        ],
        hidden * q_dim,
    )?;
    let mlp_up_proj = require_layer_st_tensor(
        st,
        l,
        &[
            "intermediate.dense.weight",
            "mlp.up_proj.weight",
            "mlp.fc1.weight",
        ],
        inter * hidden,
    )?;
    let mlp_gate_proj = find_layer_st_tensor(
        st,
        l,
        &["intermediate.gate.weight", "mlp.gate_proj.weight"],
        inter * hidden,
    )?;
    let mlp_down_proj = require_layer_st_tensor(
        st,
        l,
        &[
            "output.dense.weight",
            "mlp.down_proj.weight",
            "mlp.fc2.weight",
        ],
        hidden * inter,
    )?;

    let input_norm_weight = find_layer_st_tensor(
        st,
        l,
        &[
            "attention.output.LayerNorm.weight",
            "input_layernorm.weight",
        ],
        hidden,
    )?
    .unwrap_or_else(|| vec![1.0_f32; hidden]);
    let input_norm_bias =
        find_layer_st_tensor(st, l, &["attention.output.LayerNorm.bias"], hidden)?
            .unwrap_or_else(|| vec![0.0_f32; hidden]);
    let post_attn_norm_weight = find_layer_st_tensor(
        st,
        l,
        &["output.LayerNorm.weight", "post_attention_layernorm.weight"],
        hidden,
    )?
    .unwrap_or_else(|| vec![1.0_f32; hidden]);
    let post_attn_norm_bias = find_layer_st_tensor(st, l, &["output.LayerNorm.bias"], hidden)?
        .unwrap_or_else(|| vec![0.0_f32; hidden]);

    Ok(BidirectionalEncoderLayer {
        input_norm_weight,
        input_norm_bias,
        q_proj,
        k_proj,
        v_proj,
        o_proj,
        post_attn_norm_weight,
        post_attn_norm_bias,
        mlp_up_proj,
        mlp_gate_proj,
        mlp_down_proj,
    })
}

impl BidirectionalEncoderModel {
    /// Load a [`BidirectionalEncoderModel`] from a `.safetensors` byte archive and `config_json` (`L168.A.4`).
    ///
    /// # Errors
    /// Returns [`Error::Config`], [`Error::MissingTensor`], or [`Error::InvalidShape`] if loading fails.
    pub fn from_safetensors(
        bytes: &[u8],
        requested_arch: Option<&str>,
        config_json: &serde_json::Value,
    ) -> Result<Self> {
        let adapter = crate::arch::registry::ArchRegistry::resolve(requested_arch, config_json)
            .map_err(|err| Error::Config(err.to_string()))?;
        let spec = adapter
            .spec(config_json)
            .map_err(|err| Error::Config(err.to_string()))?;
        let meta = crate::arch::encoder::extract_encoder_metadata(adapter.id(), config_json)
            .map_err(|err| Error::Config(err.to_string()))?;
        let st = flm_safetensors::SafeTensors::from_bytes(bytes)?;
        Self::load_from_safetensors(
            &st,
            &spec,
            meta.default_pooling,
            meta.l2_normalize,
            meta.num_labels,
            meta.causal,
        )
    }

    /// Load a [`BidirectionalEncoderModel`] from a parsed [`flm_safetensors::SafeTensors`] archive (`L168.A.4`).
    ///
    /// # Errors
    /// Returns [`Error::MissingTensor`] if required embeddings, attention (`q_proj`, `k_proj`,
    /// `v_proj`, `o_proj`), or FFN weights are absent, or [`Error::InvalidShape`] on dimension mismatch.
    pub fn load_from_safetensors(
        st: &flm_safetensors::SafeTensors,
        spec: &ModelSpec,
        default_pooling: PoolingMode,
        l2_normalize: bool,
        num_labels: usize,
        causal: bool,
    ) -> Result<Self> {
        let config = build_encoder_config_from_spec(
            spec,
            default_pooling,
            l2_normalize,
            num_labels,
            causal,
        )?;
        let hidden = config.hidden_size;
        let vocab = config.vocab_size;

        let tok_cands = [
            "embeddings.word_embeddings.weight".to_owned(),
            "bert.embeddings.word_embeddings.weight".to_owned(),
            "roberta.embeddings.word_embeddings.weight".to_owned(),
            "model.embed_tokens.weight".to_owned(),
            "tok_embeddings.weight".to_owned(),
        ];
        let token_embeddings = require_encoder_st_tensor(st, &tok_cands, vocab * hidden)?;

        let pos_cands = [
            "embeddings.position_embeddings.weight",
            "bert.embeddings.position_embeddings.weight",
            "roberta.embeddings.position_embeddings.weight",
            "wpe.weight",
        ];
        let mut position_embeddings = None;
        for &name in &pos_cands {
            if st.desc(name).is_some() {
                let pos_vals = crate::loader::tensors::load_tensor_as_f32(st, name)?;
                if pos_vals.is_empty() || !pos_vals.len().is_multiple_of(hidden) {
                    return Err(Error::InvalidShape(format!(
                        "Encoder position_embeddings '{name}' len ({}) not a non-zero multiple of hidden_size ({hidden})",
                        pos_vals.len()
                    )));
                }
                position_embeddings = Some(pos_vals);
                break;
            }
        }

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for l in 0..config.num_hidden_layers {
            layers.push(load_encoder_layer_from_st(st, l, &config)?);
        }

        let final_norm_weight_cands = [
            "embeddings.LayerNorm.weight".to_owned(),
            "bert.embeddings.LayerNorm.weight".to_owned(),
            "model.norm.weight".to_owned(),
            "final_layernorm.weight".to_owned(),
        ];
        let final_norm_bias_cands = [
            "embeddings.LayerNorm.bias".to_owned(),
            "bert.embeddings.LayerNorm.bias".to_owned(),
            "final_layernorm.bias".to_owned(),
        ];
        let final_norm_weight = find_encoder_st_tensor(st, &final_norm_weight_cands, hidden)?
            .unwrap_or_else(|| vec![1.0_f32; hidden]);
        let final_norm_bias = find_encoder_st_tensor(st, &final_norm_bias_cands, hidden)?
            .unwrap_or_else(|| vec![0.0_f32; hidden]);

        let classifier = if num_labels > 0 {
            let mut named_map = HashMap::new();
            for name in st.tensors().keys() {
                named_map.insert(
                    name.clone(),
                    crate::loader::tensors::load_tensor_as_f32(st, name)?,
                );
            }
            let head_opt =
                SequenceClassifierHead::from_named_tensors(hidden, num_labels, &named_map)?;
            Some(head_opt.ok_or_else(|| Error::MissingTensor("classifier.weight".to_owned()))?)
        } else {
            None
        };

        Ok(Self {
            config,
            token_embeddings,
            position_embeddings,
            layers,
            final_norm_weight,
            final_norm_bias,
            classifier,
        })
    }

    /// Resolve an encoder or cross-encoder reranker architecture from `config_json` via
    /// [`crate::arch::registry::ArchRegistry::build_encoder_for_config`] and construct a
    /// [`BidirectionalEncoderModel`] (`L137.G.1`).
    ///
    /// # Errors
    /// Returns [`Error::Config`] if architecture resolution or specification parsing fails.
    pub fn from_config_json(
        requested_arch: Option<&str>,
        config_json: &serde_json::Value,
    ) -> Result<Self> {
        crate::arch::registry::ArchRegistry::build_encoder_for_config(requested_arch, config_json)
            .map_err(|err| Error::Config(err.to_string()))
    }

    /// Construct a [`BidirectionalEncoderModel`] from a canonical [`ModelSpec`], pooling mode,
    /// normalization flag, and optional classifier label count.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if dimensions in `spec` are zero.
    pub fn from_spec_with_options(
        spec: &ModelSpec,
        default_pooling: PoolingMode,
        l2_normalize: bool,
        num_labels: usize,
        causal: bool,
    ) -> Result<Self> {
        let config = build_encoder_config_from_spec(
            spec,
            default_pooling,
            l2_normalize,
            num_labels,
            causal,
        )?;
        let hidden_size = config.hidden_size;
        let num_hidden_layers = config.num_hidden_layers;
        let vocab_size = config.vocab_size;
        let intermediate_size = config.intermediate_size;
        let head_dim = hidden_size
            .div_euclid(config.num_attention_heads.max(1))
            .max(1);
        let q_dim = config.num_attention_heads * head_dim;
        let kv_dim = config.num_key_value_heads * head_dim;
        let use_gate = matches!(config.act_kind, ActKind::Silu | ActKind::Swiglu);

        let token_embeddings =
            deterministic_weight_vec(vocab_size * hidden_size, 0xA11C_E001, 0.08);
        let mut layers = Vec::with_capacity(num_hidden_layers);
        for l in 0..num_hidden_layers {
            let l_u64 = match u64::try_from(l).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            let base_seed = 0xB000_0000_u64.wrapping_add(l_u64.wrapping_mul(100));
            layers.push(BidirectionalEncoderLayer {
                input_norm_weight: vec![1.0_f32; hidden_size],
                input_norm_bias: vec![0.0_f32; hidden_size],
                q_proj: deterministic_weight_vec(q_dim * hidden_size, base_seed + 1, 0.06),
                k_proj: deterministic_weight_vec(kv_dim * hidden_size, base_seed + 2, 0.06),
                v_proj: deterministic_weight_vec(kv_dim * hidden_size, base_seed + 3, 0.06),
                o_proj: deterministic_weight_vec(hidden_size * q_dim, base_seed + 4, 0.06),
                post_attn_norm_weight: vec![1.0_f32; hidden_size],
                post_attn_norm_bias: vec![0.0_f32; hidden_size],
                mlp_up_proj: deterministic_weight_vec(
                    intermediate_size * hidden_size,
                    base_seed + 5,
                    0.05,
                ),
                mlp_gate_proj: use_gate.then(|| {
                    deterministic_weight_vec(intermediate_size * hidden_size, base_seed + 6, 0.05)
                }),
                mlp_down_proj: deterministic_weight_vec(
                    hidden_size * intermediate_size,
                    base_seed + 7,
                    0.05,
                ),
            });
        }

        let classifier = if num_labels > 0 {
            let w = deterministic_weight_vec(num_labels * hidden_size, 0xC1A5_51F1, 0.1);
            Some(SequenceClassifierHead::new(
                hidden_size,
                num_labels,
                w,
                vec![0.05_f32; num_labels],
            )?)
        } else {
            None
        };

        Ok(Self {
            config,
            token_embeddings,
            position_embeddings: None,
            layers,
            final_norm_weight: vec![1.0_f32; hidden_size],
            final_norm_bias: vec![0.0_f32; hidden_size],
            classifier,
        })
    }

    /// Override the [`AttentionMaskMode`] (`Bidirectional` vs `Causal`) on this encoder model.
    #[must_use]
    pub const fn with_mask_mode(mut self, mask_mode: AttentionMaskMode) -> Self {
        self.config.mask_mode = mask_mode;
        self
    }

    /// Attach or replace the cross-encoder [`SequenceClassifierHead`].
    #[must_use]
    pub fn with_classifier(mut self, head: SequenceClassifierHead) -> Self {
        self.config.num_labels = head.num_labels;
        self.classifier = Some(head);
        self
    }
}

mod forward;

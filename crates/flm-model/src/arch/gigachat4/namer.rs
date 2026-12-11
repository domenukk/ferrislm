//! `GigaChat-4` tensor namer (`GigaChat4Namer`) and `GatedNorm` site descriptors (`Track L201`).

use crate::arch::{
    deepseek::DEEPSEEK_NAMER,
    namer::{TensorName, TensorNamer, TensorRole, WeightPart},
};

const PREFIX_LAYERS: &str = "model.layers";
const PREFIX_FINAL_NORM: &str = "model.norm";
const SEG_SELF_ATTN: &str = "self_attn";
const SEG_INPUT_LN: &str = "input_layernorm";
const SEG_POST_SELF_ATTN_LN: &str = "post_self_attn_layernorm";
const SEG_POST_ATTN_LN: &str = "post_attention_layernorm";
const SEG_POST_FFN_LN: &str = "post_feedforward_layernorm";
const SEG_QA_LN: &str = "q_a_layernorm";
const SEG_KVA_LN: &str = "kv_a_layernorm";
const NAME_IN_PROJ_QKVZ: &str = "in_proj_qkvz";
const NAME_IN_PROJ_BA: &str = "in_proj_ba";
const NAME_OUT_PROJ: &str = "out_proj";
const NAME_CONV1D_W: &str = "conv1d.weight";
const NAME_A_LOG: &str = "A_log";
const NAME_DT_BIAS: &str = "dt_bias";
const NAME_NORM_W: &str = "norm.weight";
const NAME_EMBED_Q: &str = "embed_q";
const NAME_UNEMBED_OUT: &str = "unembed_out";
const NAME_GATE_PROJ: &str = "gate_proj";
const NAME_INDEXER_K_NORM: &str = "indexer.k_norm.weight";
const NAME_EXPERT_BIAS: &str = "mlp.gate.e_score_correction_bias";
const SUFFIX_GATE_UP: &str = "gate_up_projection.weight";
const SUFFIX_GATE_DOWN: &str = "gate_down_projection.weight";
const SUFFIX_WEIGHT: &str = "weight";

/// `GatedNorm` tensor site inside a `GigaChat-4` checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GigaChat4NormSite {
    /// Final norm (`model.norm`).
    FinalNorm,
    /// Pre-attention norm (`model.layers.{layer}.input_layernorm`).
    InputLayernorm(usize),
    /// Post-attention residual norm (`model.layers.{layer}.post_self_attn_layernorm`).
    PostSelfAttnLayernorm(usize),
    /// Pre-`MLP`/`MoE` norm (`model.layers.{layer}.post_attention_layernorm`).
    PostAttentionLayernorm(usize),
    /// Post-`MLP`/`MoE` residual norm (`model.layers.{layer}.post_feedforward_layernorm`).
    PostFeedforwardLayernorm(usize),
    /// `MLA` query latent norm (`model.layers.{layer}.self_attn.q_a_layernorm`).
    MlaQaLayernorm(usize),
    /// `MLA` KV latent norm (`model.layers.{layer}.self_attn.kv_a_layernorm`).
    MlaKvALayernorm(usize),
}

impl GigaChat4NormSite {
    fn prefix(self) -> String {
        match self {
            Self::FinalNorm => PREFIX_FINAL_NORM.to_owned(),
            Self::InputLayernorm(l) => format!("{PREFIX_LAYERS}.{l}.{SEG_INPUT_LN}"),
            Self::PostSelfAttnLayernorm(l) => {
                format!("{PREFIX_LAYERS}.{l}.{SEG_POST_SELF_ATTN_LN}")
            }
            Self::PostAttentionLayernorm(l) => format!("{PREFIX_LAYERS}.{l}.{SEG_POST_ATTN_LN}"),
            Self::PostFeedforwardLayernorm(l) => format!("{PREFIX_LAYERS}.{l}.{SEG_POST_FFN_LN}"),
            Self::MlaQaLayernorm(l) => format!("{PREFIX_LAYERS}.{l}.{SEG_SELF_ATTN}.{SEG_QA_LN}"),
            Self::MlaKvALayernorm(l) => format!("{PREFIX_LAYERS}.{l}.{SEG_SELF_ATTN}.{SEG_KVA_LN}"),
        }
    }
}

/// Global static instance of [`GigaChat4Namer`].
pub static GIGACHAT4_NAMER: GigaChat4Namer = GigaChat4Namer;

/// `GigaChat-4` tensor namer extending [`DEEPSEEK_NAMER`] with `GatedDeltaNet`, absorbed `MLA`
/// (`embed_q`/`unembed_out`), `gate_proj`, `GatedNorm`, and post-sublayer norms.
#[derive(Debug, Clone, Copy, Default)]
pub struct GigaChat4Namer;

impl GigaChat4Namer {
    /// Returns `model.layers.{layer}.self_attn.in_proj_qkvz.{part}`.
    #[must_use]
    pub fn in_proj_qkvz_name(&self, layer: usize, part: WeightPart) -> TensorName {
        attn_part(layer, NAME_IN_PROJ_QKVZ, part)
    }

    /// Returns `model.layers.{layer}.self_attn.in_proj_ba.{part}`.
    #[must_use]
    pub fn in_proj_ba_name(&self, layer: usize, part: WeightPart) -> TensorName {
        attn_part(layer, NAME_IN_PROJ_BA, part)
    }

    /// Returns `model.layers.{layer}.self_attn.embed_q.{part}`.
    #[must_use]
    pub fn embed_q_name(&self, layer: usize, part: WeightPart) -> TensorName {
        attn_part(layer, NAME_EMBED_Q, part)
    }

    /// Returns `model.layers.{layer}.self_attn.unembed_out.{part}`.
    #[must_use]
    pub fn unembed_out_name(&self, layer: usize, part: WeightPart) -> TensorName {
        attn_part(layer, NAME_UNEMBED_OUT, part)
    }

    /// Returns `model.layers.{layer}.self_attn.gate_proj.{part}`.
    #[must_use]
    pub fn mla_gate_proj_name(&self, layer: usize, part: WeightPart) -> TensorName {
        attn_part(layer, NAME_GATE_PROJ, part)
    }

    /// Returns `model.layers.{layer}.post_self_attn_layernorm.weight`.
    #[must_use]
    pub fn post_self_attn_layernorm_name(&self, layer: usize) -> TensorName {
        layer_norm_w(layer, SEG_POST_SELF_ATTN_LN)
    }

    /// Returns `model.layers.{layer}.post_feedforward_layernorm.weight`.
    #[must_use]
    pub fn post_feedforward_layernorm_name(&self, layer: usize) -> TensorName {
        layer_norm_w(layer, SEG_POST_FFN_LN)
    }

    /// Returns `[weight, gate_up_projection.weight, gate_down_projection.weight]` for `site`.
    #[must_use]
    pub fn gated_norm_names(&self, site: GigaChat4NormSite) -> [TensorName; 3] {
        let p = site.prefix();
        [
            TensorName::new(format!("{p}.{SUFFIX_WEIGHT}")),
            TensorName::new(format!("{p}.{SUFFIX_GATE_UP}")),
            TensorName::new(format!("{p}.{SUFFIX_GATE_DOWN}")),
        ]
    }

    /// Returns `[wq_b, wk, weights_proj]` names for the `DSA` indexer on `layer`.
    #[must_use]
    pub fn dsa_indexer_names(&self, layer: usize, part: WeightPart) -> [TensorName; 3] {
        [
            DEEPSEEK_NAMER.dsa_indexer_q_proj_name(layer, part),
            DEEPSEEK_NAMER.dsa_indexer_k_proj_name(layer, part),
            DEEPSEEK_NAMER.dsa_indexer_weights_proj_name(layer, part),
        ]
    }

    /// Returns `model.layers.{layer}.self_attn.indexer.k_norm.weight`.
    #[must_use]
    pub fn dsa_indexer_k_norm_name(&self, layer: usize) -> TensorName {
        attn_leaf(layer, NAME_INDEXER_K_NORM)
    }
}

impl TensorNamer for GigaChat4Namer {
    fn name(&self, role: TensorRole, part: WeightPart) -> Option<TensorName> {
        let is_w = part == WeightPart::Weight;
        match role {
            TensorRole::KdaQkvProj(l) => Some(self.in_proj_qkvz_name(l, part)),
            TensorRole::KdaBProj(l) => Some(self.in_proj_ba_name(l, part)),
            TensorRole::KdaOProj(l) => Some(attn_part(l, NAME_OUT_PROJ, part)),
            TensorRole::KdaConv1d(l) => is_w.then(|| attn_leaf(l, NAME_CONV1D_W)),
            TensorRole::KdaALog(l) => is_w.then(|| attn_leaf(l, NAME_A_LOG)),
            TensorRole::KdaDtBias(l) => is_w.then(|| attn_leaf(l, NAME_DT_BIAS)),
            TensorRole::KdaONorm(l) => is_w.then(|| attn_leaf(l, NAME_NORM_W)),
            TensorRole::MlaGProj(l) => Some(self.mla_gate_proj_name(l, part)),
            TensorRole::MoeExpertBias(l) => matches!(part, WeightPart::Weight | WeightPart::Biases)
                .then(|| TensorName::new(format!("{PREFIX_LAYERS}.{l}.{NAME_EXPERT_BIAS}"))),
            other => DEEPSEEK_NAMER.name(other, part),
        }
    }
}

fn attn_part(l: usize, proj: &str, p: WeightPart) -> TensorName {
    TensorName::new(format!(
        "{PREFIX_LAYERS}.{l}.{SEG_SELF_ATTN}.{proj}.{}",
        p.as_str()
    ))
}

fn attn_leaf(l: usize, leaf: &str) -> TensorName {
    TensorName::new(format!("{PREFIX_LAYERS}.{l}.{SEG_SELF_ATTN}.{leaf}"))
}

fn layer_norm_w(l: usize, seg: &str) -> TensorName {
    TensorName::new(format!("{PREFIX_LAYERS}.{l}.{seg}.{SUFFIX_WEIGHT}"))
}

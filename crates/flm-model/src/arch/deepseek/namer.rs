//! `DeepSeek` architecture tensor naming implementation.

use crate::arch::namer::{TensorName, TensorNamer, TensorRole, WeightPart};

/// Constant string for word embedding tensor prefix: `"model.embed_tokens"`.
pub const PATTERN_DEEPSEEK_EMBED_TOKENS: &str = "model.embed_tokens";
/// Constant string for final normalization weight: `"model.norm.weight"`.
pub const PATTERN_DEEPSEEK_FINAL_NORM: &str = "model.norm.weight";
/// Constant string for language model output head: `"lm_head"`.
pub const PATTERN_DEEPSEEK_LM_HEAD: &str = "lm_head";
/// Constant string for `DeepSeek-V4` compressed `MQA-512` KV projection tensor suffix: `"wkv"`.
pub const PATTERN_DEEPSEEK_WKV: &str = crate::arch::deepseek::hybrid::TENSOR_NAME_WKV;
const PREFIX_DEEPSEEK_LAYERS: &str = "model.layers";
const SEGMENT_DEEPSEEK_SELF_ATTN: &str = "self_attn";
const SEGMENT_DEEPSEEK_INDEXER: &str = "indexer";
const NAME_DSA_WQ_B: &str = "wq_b";
const NAME_DSA_WK: &str = "wk";
const NAME_DSA_WEIGHTS_PROJ: &str = "weights_proj";

/// Global static instance of `DeepSeekNamer`.
pub static DEEPSEEK_NAMER: DeepSeekNamer = DeepSeekNamer;

/// `DeepSeek` architecture tensor namer.
#[derive(Debug, Clone, Copy, Default)]
pub struct DeepSeekNamer;

fn name_global_or_norm(role: TensorRole, part: WeightPart) -> Option<TensorName> {
    let part_str = part.as_str();
    match role {
        TensorRole::TokenEmbedding => Some(TensorName::new(format!(
            "{PATTERN_DEEPSEEK_EMBED_TOKENS}.{part_str}"
        ))),
        TensorRole::FinalNorm => {
            if part == WeightPart::Weight {
                Some(TensorName::new(PATTERN_DEEPSEEK_FINAL_NORM.to_owned()))
            } else {
                None
            }
        }
        TensorRole::LmHead => Some(TensorName::new(format!(
            "{PATTERN_DEEPSEEK_LM_HEAD}.{part_str}"
        ))),
        TensorRole::LayerInputNorm(l) => {
            if part == WeightPart::Weight {
                Some(TensorName::new(format!(
                    "model.layers.{l}.input_layernorm.weight"
                )))
            } else {
                None
            }
        }
        TensorRole::LayerPostAttentionNorm(l) => {
            if part == WeightPart::Weight {
                Some(TensorName::new(format!(
                    "model.layers.{l}.post_attention_layernorm.weight"
                )))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn name_mla(role: TensorRole, part: WeightPart) -> Option<TensorName> {
    let part_str = part.as_str();
    match role {
        TensorRole::MlaQaProj(l) => Some(TensorName::new(format!(
            "model.layers.{l}.self_attn.q_a_proj.{part_str}"
        ))),
        TensorRole::MlaQaLayernorm(l) => {
            if part == WeightPart::Weight {
                Some(TensorName::new(format!(
                    "model.layers.{l}.self_attn.q_a_layernorm.weight"
                )))
            } else {
                None
            }
        }
        TensorRole::MlaQbProj(l) => Some(TensorName::new(format!(
            "model.layers.{l}.self_attn.q_b_proj.{part_str}"
        ))),
        TensorRole::MlaKvAProj(l) => Some(TensorName::new(format!(
            "model.layers.{l}.self_attn.kv_a_proj_with_mqa.{part_str}"
        ))),
        TensorRole::MlaKvALayernorm(l) => {
            if part == WeightPart::Weight {
                Some(TensorName::new(format!(
                    "model.layers.{l}.self_attn.kv_a_layernorm.weight"
                )))
            } else {
                None
            }
        }
        TensorRole::MlaKvBProj(l) => Some(TensorName::new(format!(
            "model.layers.{l}.self_attn.kv_b_proj.{part_str}"
        ))),
        TensorRole::MlaDense(l) | TensorRole::GqaOProj(l) => Some(TensorName::new(format!(
            "model.layers.{l}.self_attn.o_proj.{part_str}"
        ))),
        _ => None,
    }
}

fn name_mlp_or_moe(role: TensorRole, part: WeightPart) -> Option<TensorName> {
    let part_str = part.as_str();
    match role {
        TensorRole::DenseGateProj(l) => Some(TensorName::new(format!(
            "model.layers.{l}.mlp.gate_proj.{part_str}"
        ))),
        TensorRole::DenseUpProj(l) => Some(TensorName::new(format!(
            "model.layers.{l}.mlp.up_proj.{part_str}"
        ))),
        TensorRole::DenseDownProj(l) => Some(TensorName::new(format!(
            "model.layers.{l}.mlp.down_proj.{part_str}"
        ))),
        TensorRole::MoeRouterGate(l) => {
            if part == WeightPart::Weight {
                Some(TensorName::new(format!("model.layers.{l}.mlp.gate.weight")))
            } else {
                None
            }
        }
        TensorRole::MoeExpertBias(l) => {
            if part == WeightPart::Weight {
                Some(TensorName::new(format!(
                    "model.layers.{l}.mlp.gate.expert_bias"
                )))
            } else {
                None
            }
        }
        TensorRole::MoeSharedGateProj(l) => Some(TensorName::new(format!(
            "model.layers.{l}.mlp.shared_experts.gate_proj.{part_str}"
        ))),
        TensorRole::MoeSharedUpProj(l) => Some(TensorName::new(format!(
            "model.layers.{l}.mlp.shared_experts.up_proj.{part_str}"
        ))),
        TensorRole::MoeSharedDownProj(l) => Some(TensorName::new(format!(
            "model.layers.{l}.mlp.shared_experts.down_proj.{part_str}"
        ))),
        TensorRole::MoeExpertsGateProj(l) => Some(TensorName::new(format!(
            "model.layers.{l}.mlp.experts.gate_proj.{part_str}"
        ))),
        TensorRole::MoeExpertsUpProj(l) => Some(TensorName::new(format!(
            "model.layers.{l}.mlp.experts.up_proj.{part_str}"
        ))),
        TensorRole::MoeExpertsDownProj(l) => Some(TensorName::new(format!(
            "model.layers.{l}.mlp.experts.down_proj.{part_str}"
        ))),
        TensorRole::MoeExpertGateProj { layer, expert } => Some(TensorName::new(format!(
            "model.layers.{layer}.mlp.experts.{expert}.gate_proj.{part_str}"
        ))),
        TensorRole::MoeExpertUpProj { layer, expert } => Some(TensorName::new(format!(
            "model.layers.{layer}.mlp.experts.{expert}.up_proj.{part_str}"
        ))),
        TensorRole::MoeExpertDownProj { layer, expert } => Some(TensorName::new(format!(
            "model.layers.{layer}.mlp.experts.{expert}.down_proj.{part_str}"
        ))),
        _ => None,
    }
}

impl DeepSeekNamer {
    /// Return the `DSA` Lightning Indexer query projection tensor name (`model.layers.{layer}.self_attn.indexer.wq_b.{part}`, `L137.C.2`).
    #[must_use]
    pub fn dsa_indexer_q_proj_name(&self, layer: usize, part: WeightPart) -> TensorName {
        TensorName::new(format!(
            "{PREFIX_DEEPSEEK_LAYERS}.{layer}.{SEGMENT_DEEPSEEK_SELF_ATTN}.{SEGMENT_DEEPSEEK_INDEXER}.{NAME_DSA_WQ_B}.{}",
            part.as_str()
        ))
    }

    /// Return the `DSA` Lightning Indexer key projection tensor name (`model.layers.{layer}.self_attn.indexer.wk.{part}`, `L137.C.2`).
    #[must_use]
    pub fn dsa_indexer_k_proj_name(&self, layer: usize, part: WeightPart) -> TensorName {
        TensorName::new(format!(
            "{PREFIX_DEEPSEEK_LAYERS}.{layer}.{SEGMENT_DEEPSEEK_SELF_ATTN}.{SEGMENT_DEEPSEEK_INDEXER}.{NAME_DSA_WK}.{}",
            part.as_str()
        ))
    }

    /// Return the `DSA` Lightning Indexer head weight projection tensor name (`model.layers.{layer}.self_attn.indexer.weights_proj.{part}`, `L137.C.2`).
    #[must_use]
    pub fn dsa_indexer_weights_proj_name(&self, layer: usize, part: WeightPart) -> TensorName {
        TensorName::new(format!(
            "{PREFIX_DEEPSEEK_LAYERS}.{layer}.{SEGMENT_DEEPSEEK_SELF_ATTN}.{SEGMENT_DEEPSEEK_INDEXER}.{NAME_DSA_WEIGHTS_PROJ}.{}",
            part.as_str()
        ))
    }

    /// Return the `DeepSeek-V4` compressed `MQA-512` `wkv` projection tensor name (`model.layers.{layer}.self_attn.wkv.{part}`, `L198.C`).
    #[must_use]
    pub fn mqa_wkv_proj_name(&self, layer: usize, part: WeightPart) -> TensorName {
        TensorName::new(format!(
            "{PREFIX_DEEPSEEK_LAYERS}.{layer}.{SEGMENT_DEEPSEEK_SELF_ATTN}.{PATTERN_DEEPSEEK_WKV}.{}",
            part.as_str()
        ))
    }
}

impl TensorNamer for DeepSeekNamer {
    fn name(&self, role: TensorRole, part: WeightPart) -> Option<TensorName> {
        name_global_or_norm(role, part)
            .or_else(|| name_mla(role, part))
            .or_else(|| name_mlp_or_moe(role, part))
    }
}

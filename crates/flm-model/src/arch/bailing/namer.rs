//! Bailing architecture tensor naming implementation and pattern constants.

use crate::arch::namer::{TensorName, TensorNamer, TensorRole, WeightPart};

/// Word embeddings tensor prefix: `"model.word_embeddings"`.
pub const PATTERN_WORD_EMBEDDINGS: &str = "model.word_embeddings";

/// Final model `RMSNorm` tensor name: `"model.norm.weight"`.
pub const PATTERN_FINAL_NORM: &str = "model.norm.weight";

/// Language model head tensor prefix: `"lm_head"`.
pub const PATTERN_LM_HEAD: &str = "lm_head";

/// Layers container prefix: `"model.layers"`.
pub const PREFIX_LAYERS: &str = "model.layers";

/// Input layernorm tensor suffix: `"input_layernorm.weight"`.
pub const SUFFIX_INPUT_LAYERNORM: &str = "input_layernorm.weight";

/// Post-attention layernorm tensor suffix: `"post_attention_layernorm.weight"`.
pub const SUFFIX_POST_ATTENTION_LAYERNORM: &str = "post_attention_layernorm.weight";

/// Attention sub-module prefix: `"attention"`.
pub const PREFIX_ATTENTION: &str = "attention";

/// MLP sub-module prefix: `"mlp"`.
pub const PREFIX_MLP: &str = "mlp";

/// Shared experts prefix: `"shared_experts"`.
pub const PREFIX_SHARED_EXPERTS: &str = "shared_experts";

/// Routed experts prefix: `"experts"`.
pub const PREFIX_EXPERTS: &str = "experts";

/// Weight extension: `"weight"`.
pub const EXT_WEIGHT: &str = "weight";

/// Scales extension: `"scales"`.
pub const EXT_SCALES: &str = "scales";

/// Biases extension: `"biases"`.
pub const EXT_BIASES: &str = "biases";

/// KDA query projection name: `"q_proj"`.
pub const NAME_KDA_Q_PROJ: &str = "q_proj";
/// KDA key projection name: `"k_proj"`.
pub const NAME_KDA_K_PROJ: &str = "k_proj";
/// KDA value projection name: `"v_proj"`.
pub const NAME_KDA_V_PROJ: &str = "v_proj";
/// KDA forget-gate projection name: `"f_proj"`.
pub const NAME_KDA_F_PROJ: &str = "f_proj";
/// KDA output-gate projection name: `"g_proj"`.
pub const NAME_KDA_G_PROJ: &str = "g_proj";
/// KDA write-strength projection name: `"b_proj"`.
pub const NAME_KDA_B_PROJ: &str = "b_proj";
/// KDA output projection name: `"o_proj"`.
pub const NAME_KDA_O_PROJ: &str = "o_proj";

/// KDA depthwise short convolution Q weights name: `"q_conv1d.weight"`.
pub const NAME_KDA_Q_CONV: &str = "q_conv1d.weight";
/// KDA depthwise short convolution K weights name: `"k_conv1d.weight"`.
pub const NAME_KDA_K_CONV: &str = "k_conv1d.weight";
/// KDA depthwise short convolution V weights name: `"v_conv1d.weight"`.
pub const NAME_KDA_V_CONV: &str = "v_conv1d.weight";
/// KDA per-head log decay rates name: `"A_log"`.
pub const NAME_KDA_A_LOG: &str = "A_log";
/// KDA delta-t bias vector name: `"dt_bias"`.
pub const NAME_KDA_DT_BIAS: &str = "dt_bias";
/// KDA output `RMSNorm` scale name: `"o_norm.weight"`.
pub const NAME_KDA_O_NORM: &str = "o_norm.weight";

/// MLA query down-projection name: `"q_a_proj"`.
pub const NAME_MLA_Q_A_PROJ: &str = "q_a_proj";
/// MLA query latent rank layernorm name: `"q_a_layernorm.weight"`.
pub const NAME_MLA_Q_A_LAYERNORM: &str = "q_a_layernorm.weight";
/// MLA query up-projection name: `"q_b_proj"`.
pub const NAME_MLA_Q_B_PROJ: &str = "q_b_proj";
/// MLA KV down-projection name: `"kv_a_proj_with_mqa"`.
pub const NAME_MLA_KV_A_PROJ: &str = "kv_a_proj_with_mqa";
/// MLA KV latent layernorm name: `"kv_a_layernorm.weight"`.
pub const NAME_MLA_KV_A_LAYERNORM: &str = "kv_a_layernorm.weight";
/// MLA KV up-projection name: `"kv_b_proj"`.
pub const NAME_MLA_KV_B_PROJ: &str = "kv_b_proj";
/// MLA head gate projection name: `"g_proj"`.
pub const NAME_MLA_G_PROJ: &str = "g_proj";
/// MLA output dense projection name: `"dense"`.
pub const NAME_MLA_DENSE: &str = "dense";

/// Dense MLP and `MoE` expert gate projection name: `"gate_proj"`.
pub const NAME_GATE_PROJ: &str = "gate_proj";
/// Dense MLP and `MoE` expert up projection name: `"up_proj"`.
pub const NAME_UP_PROJ: &str = "up_proj";
/// Dense MLP and `MoE` expert down projection name: `"down_proj"`.
pub const NAME_DOWN_PROJ: &str = "down_proj";

/// `MoE` router gate weight tensor name: `"gate.weight"`.
pub const NAME_ROUTER_GATE_WEIGHT: &str = "gate.weight";
/// `MoE` router expert selection bias tensor name: `"gate.expert_bias"`.
pub const NAME_ROUTER_EXPERT_BIAS: &str = "gate.expert_bias";

const fn part_suffix(part: WeightPart) -> &'static str {
    match part {
        WeightPart::Weight => EXT_WEIGHT,
        WeightPart::Scales => EXT_SCALES,
        WeightPart::Biases => EXT_BIASES,
        WeightPart::GIdx => "g_idx",
    }
}

fn quant_linear(prefix: &str, part: WeightPart) -> TensorName {
    TensorName::new(format!("{prefix}.{}", part_suffix(part)))
}

fn layer_attn_quant(layer: usize, proj: &str, part: WeightPart) -> TensorName {
    TensorName::new(format!(
        "{PREFIX_LAYERS}.{layer}.{PREFIX_ATTENTION}.{proj}.{}",
        part_suffix(part)
    ))
}

fn layer_mlp_quant(layer: usize, sub: &str, proj: &str, part: WeightPart) -> TensorName {
    TensorName::new(format!(
        "{PREFIX_LAYERS}.{layer}.{PREFIX_MLP}.{sub}.{proj}.{}",
        part_suffix(part)
    ))
}

fn layer_dense_quant(layer: usize, proj: &str, part: WeightPart) -> TensorName {
    TensorName::new(format!(
        "{PREFIX_LAYERS}.{layer}.{PREFIX_MLP}.{proj}.{}",
        part_suffix(part)
    ))
}

fn name_global_or_norm(role: TensorRole, part: WeightPart) -> Option<TensorName> {
    match role {
        TensorRole::TokenEmbedding => Some(quant_linear(PATTERN_WORD_EMBEDDINGS, part)),
        TensorRole::LmHead => Some(quant_linear(PATTERN_LM_HEAD, part)),
        TensorRole::FinalNorm => match part {
            WeightPart::Weight => Some(TensorName::new(PATTERN_FINAL_NORM.to_owned())),
            _ => None,
        },
        TensorRole::LayerInputNorm(l) => match part {
            WeightPart::Weight => Some(TensorName::new(format!(
                "{PREFIX_LAYERS}.{l}.{SUFFIX_INPUT_LAYERNORM}"
            ))),
            _ => None,
        },
        TensorRole::LayerPostAttentionNorm(l) => match part {
            WeightPart::Weight => Some(TensorName::new(format!(
                "{PREFIX_LAYERS}.{l}.{SUFFIX_POST_ATTENTION_LAYERNORM}"
            ))),
            _ => None,
        },
        _ => None,
    }
}

fn name_kda(role: TensorRole, part: WeightPart) -> Option<TensorName> {
    match role {
        TensorRole::KdaQProj(l) => Some(layer_attn_quant(l, NAME_KDA_Q_PROJ, part)),
        TensorRole::KdaKProj(l) => Some(layer_attn_quant(l, NAME_KDA_K_PROJ, part)),
        TensorRole::KdaVProj(l) => Some(layer_attn_quant(l, NAME_KDA_V_PROJ, part)),
        TensorRole::KdaFProj(l) => Some(layer_attn_quant(l, NAME_KDA_F_PROJ, part)),
        TensorRole::KdaGProj(l) => Some(layer_attn_quant(l, NAME_KDA_G_PROJ, part)),
        TensorRole::KdaBProj(l) => Some(layer_attn_quant(l, NAME_KDA_B_PROJ, part)),
        TensorRole::KdaOProj(l) => Some(layer_attn_quant(l, NAME_KDA_O_PROJ, part)),
        TensorRole::KdaQConv(l) => match part {
            WeightPart::Weight => Some(TensorName::new(format!(
                "{PREFIX_LAYERS}.{l}.{PREFIX_ATTENTION}.{NAME_KDA_Q_CONV}"
            ))),
            _ => None,
        },
        TensorRole::KdaKConv(l) => match part {
            WeightPart::Weight => Some(TensorName::new(format!(
                "{PREFIX_LAYERS}.{l}.{PREFIX_ATTENTION}.{NAME_KDA_K_CONV}"
            ))),
            _ => None,
        },
        TensorRole::KdaVConv(l) => match part {
            WeightPart::Weight => Some(TensorName::new(format!(
                "{PREFIX_LAYERS}.{l}.{PREFIX_ATTENTION}.{NAME_KDA_V_CONV}"
            ))),
            _ => None,
        },
        TensorRole::KdaALog(l) => match part {
            WeightPart::Weight => Some(TensorName::new(format!(
                "{PREFIX_LAYERS}.{l}.{PREFIX_ATTENTION}.{NAME_KDA_A_LOG}"
            ))),
            _ => None,
        },
        TensorRole::KdaDtBias(l) => match part {
            WeightPart::Weight => Some(TensorName::new(format!(
                "{PREFIX_LAYERS}.{l}.{PREFIX_ATTENTION}.{NAME_KDA_DT_BIAS}"
            ))),
            _ => None,
        },
        TensorRole::KdaONorm(l) => match part {
            WeightPart::Weight => Some(TensorName::new(format!(
                "{PREFIX_LAYERS}.{l}.{PREFIX_ATTENTION}.{NAME_KDA_O_NORM}"
            ))),
            _ => None,
        },
        _ => None,
    }
}

fn name_mla(role: TensorRole, part: WeightPart) -> Option<TensorName> {
    match role {
        TensorRole::MlaQaProj(l) => Some(layer_attn_quant(l, NAME_MLA_Q_A_PROJ, part)),
        TensorRole::MlaQaLayernorm(l) => match part {
            WeightPart::Weight => Some(TensorName::new(format!(
                "{PREFIX_LAYERS}.{l}.{PREFIX_ATTENTION}.{NAME_MLA_Q_A_LAYERNORM}"
            ))),
            _ => None,
        },
        TensorRole::MlaQbProj(l) => Some(layer_attn_quant(l, NAME_MLA_Q_B_PROJ, part)),
        TensorRole::MlaKvAProj(l) => Some(layer_attn_quant(l, NAME_MLA_KV_A_PROJ, part)),
        TensorRole::MlaKvALayernorm(l) => match part {
            WeightPart::Weight => Some(TensorName::new(format!(
                "{PREFIX_LAYERS}.{l}.{PREFIX_ATTENTION}.{NAME_MLA_KV_A_LAYERNORM}"
            ))),
            _ => None,
        },
        TensorRole::MlaKvBProj(l) => Some(layer_attn_quant(l, NAME_MLA_KV_B_PROJ, part)),
        TensorRole::MlaGProj(l) => Some(layer_attn_quant(l, NAME_MLA_G_PROJ, part)),
        TensorRole::MlaDense(l) => Some(layer_attn_quant(l, NAME_MLA_DENSE, part)),
        _ => None,
    }
}

fn name_mlp(role: TensorRole, part: WeightPart) -> Option<TensorName> {
    match role {
        TensorRole::DenseGateProj(l) => Some(layer_dense_quant(l, NAME_GATE_PROJ, part)),
        TensorRole::DenseUpProj(l) => Some(layer_dense_quant(l, NAME_UP_PROJ, part)),
        TensorRole::DenseDownProj(l) => Some(layer_dense_quant(l, NAME_DOWN_PROJ, part)),
        TensorRole::MoeRouterGate(l) => match part {
            WeightPart::Weight => Some(TensorName::new(format!(
                "{PREFIX_LAYERS}.{l}.{PREFIX_MLP}.{NAME_ROUTER_GATE_WEIGHT}"
            ))),
            _ => None,
        },
        TensorRole::MoeExpertBias(l) => match part {
            WeightPart::Weight => Some(TensorName::new(format!(
                "{PREFIX_LAYERS}.{l}.{PREFIX_MLP}.{NAME_ROUTER_EXPERT_BIAS}"
            ))),
            _ => None,
        },
        TensorRole::MoeSharedGateProj(l) => Some(layer_mlp_quant(
            l,
            PREFIX_SHARED_EXPERTS,
            NAME_GATE_PROJ,
            part,
        )),
        TensorRole::MoeSharedUpProj(l) => Some(layer_mlp_quant(
            l,
            PREFIX_SHARED_EXPERTS,
            NAME_UP_PROJ,
            part,
        )),
        TensorRole::MoeSharedDownProj(l) => Some(layer_mlp_quant(
            l,
            PREFIX_SHARED_EXPERTS,
            NAME_DOWN_PROJ,
            part,
        )),
        TensorRole::MoeExpertsGateProj(l) => {
            Some(layer_mlp_quant(l, PREFIX_EXPERTS, NAME_GATE_PROJ, part))
        }
        TensorRole::MoeExpertsUpProj(l) => {
            Some(layer_mlp_quant(l, PREFIX_EXPERTS, NAME_UP_PROJ, part))
        }
        TensorRole::MoeExpertsDownProj(l) => {
            Some(layer_mlp_quant(l, PREFIX_EXPERTS, NAME_DOWN_PROJ, part))
        }
        _ => None,
    }
}

/// Tensor namer for the Bailing architecture family.
#[derive(Debug, Clone, Copy, Default)]
pub struct BailingNamer;

impl TensorNamer for BailingNamer {
    fn name(&self, role: TensorRole, part: WeightPart) -> Option<TensorName> {
        name_global_or_norm(role, part)
            .or_else(|| name_kda(role, part))
            .or_else(|| name_mla(role, part))
            .or_else(|| name_mlp(role, part))
    }
}

/// Static instance of `BailingNamer`.
pub static BAILING_NAMER: BailingNamer = BailingNamer;

//! Bidirectional Encoder & Cross-Encoder Reranker architecture adapters (`L137.G.1`, `docs/design/llama_cpp_parity.md` §7.1).
//!
//! Implements adapters for:
//! - `bert` ([`BertArch`], [`ARCH_ID_BERT`])
//! - `modern-bert` ([`ModernBertArch`], [`ARCH_ID_MODERN_BERT`])
//! - `nomic-bert` ([`NomicBertArch`], [`ARCH_ID_NOMIC_BERT`])
//! - `nomic-bert-moe` ([`NomicBertMoeArch`], [`ARCH_ID_NOMIC_BERT_MOE`])
//! - `jina-bert-v2` ([`JinaBertV2Arch`], [`ARCH_ID_JINA_BERT_V2`])
//! - `jina-bert-v3` ([`JinaBertV3Arch`], [`ARCH_ID_JINA_BERT_V3`])
//! - `eurobert` ([`EuroBertArch`], [`ARCH_ID_EUROBERT`])
//! - `neo-bert` ([`NeoBertArch`], [`ARCH_ID_NEO_BERT`])
//! - `gemma-embedding` ([`GemmaEmbeddingArch`], [`ARCH_ID_GEMMA_EMBEDDING`])
//! - `llama-embed` ([`LlamaEmbedArch`], [`ARCH_ID_LLAMA_EMBED`])
//! - `t5encoder` ([`T5EncoderArch`], [`ARCH_ID_T5_ENCODER`])

use flm_common::{
    ActKind, ArchId, ArchQuirks, AttentionKind, AttentionSpec, CfgIdx, DenseMlpSpec, Dims,
    ExpertCount, ExpertLayout, GqaSpec, HeadCount, LayerIdx, LayerPlan, MlpKind, MlpSpec,
    ModelSpec, MoeSpec, NormKind, NormSpec, ResidencyPolicy, RopeScaling, RopeSpec, RopeStyle,
    SoftmaxTopKSpec, StreamOptions, WindowSize,
};
use serde_json::Value;

use crate::{
    arch::{
        helpers::{
            extract_max_position_embeddings, extract_quant_scheme, get_bool_opt, get_f64_opt,
            parse_positive_usize_any, parse_usize_opt, require_positive_usize_any,
        },
        namer::{TensorName, TensorNamer, TensorRole, WeightPart},
        registry::{
            ArchError, Architecture, Confidence, Detection, ERR_EXPECTED_JSON_OBJECT, RejectReason,
        },
    },
    modules::encoder::{AttentionMaskMode, BidirectionalEncoderModel, PoolingMode},
};

/// Architecture ID for classic `BERT` / `RoBERTa` / `XLM-RoBERTa` / `DeBERTa-v2` (`"bert"`).
pub const ARCH_ID_BERT: ArchId = ArchId("bert");
/// Architecture ID for `ModernBERT` (`"modern-bert"`).
pub const ARCH_ID_MODERN_BERT: ArchId = ArchId("modern-bert");
/// Architecture ID for `Nomic-BERT` (`"nomic-bert"`).
pub const ARCH_ID_NOMIC_BERT: ArchId = ArchId("nomic-bert");
/// Architecture ID for `Nomic-BERT-MoE` (`"nomic-bert-moe"`).
pub const ARCH_ID_NOMIC_BERT_MOE: ArchId = ArchId("nomic-bert-moe");
/// Architecture ID for `Jina-BERT-v2` (`"jina-bert-v2"`).
pub const ARCH_ID_JINA_BERT_V2: ArchId = ArchId("jina-bert-v2");
/// Architecture ID for `Jina-BERT-v3` (`"jina-bert-v3"`).
pub const ARCH_ID_JINA_BERT_V3: ArchId = ArchId("jina-bert-v3");
/// Architecture ID for `EuroBERT` (`"eurobert"`).
pub const ARCH_ID_EUROBERT: ArchId = ArchId("eurobert");
/// Architecture ID for `NeoBERT` (`"neo-bert"`).
pub const ARCH_ID_NEO_BERT: ArchId = ArchId("neo-bert");
/// Architecture ID for `Gemma-Embedding` / `EmbeddingGemma` (`"gemma-embedding"`).
pub const ARCH_ID_GEMMA_EMBEDDING: ArchId = ArchId("gemma-embedding");
/// Architecture ID for bidirectional `Llama-Embed` / `NV-Embed` (`"llama-embed"`).
pub const ARCH_ID_LLAMA_EMBED: ArchId = ArchId("llama-embed");
/// Architecture ID for `T5Encoder` / `UMT5Encoder` (`"t5encoder"`).
pub const ARCH_ID_T5_ENCODER: ArchId = ArchId("t5encoder");

/// Global static instance of [`EncoderNamer`].
pub static ENCODER_NAMER: EncoderNamer = EncoderNamer;

/// Tensor namer for BERT-family encoders and cross-encoder sequence classifiers (`L137.G.1`).
#[derive(Debug, Clone, Copy, Default)]
pub struct EncoderNamer;

impl TensorNamer for EncoderNamer {
    fn name(&self, role: TensorRole, part: WeightPart) -> Option<TensorName> {
        let part_str = part.as_str();
        match role {
            TensorRole::TokenEmbedding => Some(TensorName::new(format!(
                "embeddings.word_embeddings.{part_str}"
            ))),
            TensorRole::FinalNorm => {
                if part == WeightPart::Weight {
                    Some(TensorName::new("embeddings.LayerNorm.weight".to_owned()))
                } else if part == WeightPart::Biases {
                    Some(TensorName::new("embeddings.LayerNorm.bias".to_owned()))
                } else {
                    None
                }
            }
            TensorRole::LmHead | TensorRole::ClassifierHead => match part {
                WeightPart::Weight => Some(TensorName::new("classifier.weight".to_owned())),
                WeightPart::Biases => Some(TensorName::new("classifier.bias".to_owned())),
                _ => None,
            },
            TensorRole::PoolerDense => match part {
                WeightPart::Weight => Some(TensorName::new("pooler.dense.weight".to_owned())),
                WeightPart::Biases => Some(TensorName::new("pooler.dense.bias".to_owned())),
                _ => None,
            },
            TensorRole::LayerInputNorm(l) => match part {
                WeightPart::Weight => Some(TensorName::new(format!(
                    "encoder.layer.{l}.attention.output.LayerNorm.weight"
                ))),
                WeightPart::Biases => Some(TensorName::new(format!(
                    "encoder.layer.{l}.attention.output.LayerNorm.bias"
                ))),
                _ => None,
            },
            TensorRole::LayerPostAttentionNorm(l) => match part {
                WeightPart::Weight => Some(TensorName::new(format!(
                    "encoder.layer.{l}.output.LayerNorm.weight"
                ))),
                WeightPart::Biases => Some(TensorName::new(format!(
                    "encoder.layer.{l}.output.LayerNorm.bias"
                ))),
                _ => None,
            },
            TensorRole::GqaQProj(l) => Some(TensorName::new(format!(
                "encoder.layer.{l}.attention.self.query.{part_str}"
            ))),
            TensorRole::GqaKProj(l) => Some(TensorName::new(format!(
                "encoder.layer.{l}.attention.self.key.{part_str}"
            ))),
            TensorRole::GqaVProj(l) => Some(TensorName::new(format!(
                "encoder.layer.{l}.attention.self.value.{part_str}"
            ))),
            TensorRole::GqaOProj(l) => Some(TensorName::new(format!(
                "encoder.layer.{l}.attention.output.dense.{part_str}"
            ))),
            TensorRole::DenseGateProj(l) => Some(TensorName::new(format!(
                "encoder.layer.{l}.intermediate.gate.{part_str}"
            ))),
            TensorRole::DenseUpProj(l) => Some(TensorName::new(format!(
                "encoder.layer.{l}.intermediate.dense.{part_str}"
            ))),
            TensorRole::DenseDownProj(l) => Some(TensorName::new(format!(
                "encoder.layer.{l}.output.dense.{part_str}"
            ))),
            TensorRole::MoeRouterGate(l) => {
                if part == WeightPart::Weight {
                    Some(TensorName::new(format!(
                        "encoder.layer.{l}.mlp.router.weight"
                    )))
                } else {
                    None
                }
            }
            TensorRole::MoeExpertsGateProj(l) => Some(TensorName::new(format!(
                "encoder.layer.{l}.mlp.experts.gate_proj.{part_str}"
            ))),
            TensorRole::MoeExpertsUpProj(l) => Some(TensorName::new(format!(
                "encoder.layer.{l}.mlp.experts.up_proj.{part_str}"
            ))),
            TensorRole::MoeExpertsDownProj(l) => Some(TensorName::new(format!(
                "encoder.layer.{l}.mlp.experts.down_proj.{part_str}"
            ))),
            _ => None,
        }
    }
}

/// Extracted bidirectional encoder & reranker execution metadata (`L137.G.1`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncoderArchMetadata {
    /// Resolved encoder [`ArchId`].
    pub arch: ArchId,
    /// Whether causal masking is enabled (`false` for bidirectional encoders).
    pub causal: bool,
    /// Attention mask mode (`AttentionMaskMode::Bidirectional` when `causal == false`).
    pub mask_mode: AttentionMaskMode,
    /// Default sequence pooling mode (`Cls`, `Mean`, `Last`).
    pub default_pooling: PoolingMode,
    /// Whether embeddings are $L_2$-normalized by default.
    pub l2_normalize: bool,
    /// Number of sequence classification labels (`0` if pure embedding model, `>= 1` for reranker/classifier).
    pub num_labels: usize,
    /// Whether a cross-encoder classification head (`classifier.weight`, `classifier.bias`) is active.
    pub has_classifier_head: bool,
}

fn default_pooling_for_encoder(arch: ArchId) -> PoolingMode {
    match arch.as_str() {
        "bert" | "jina-bert-v2" | "jina-bert-v3" => PoolingMode::Cls,
        "llama-embed" => PoolingMode::Last,
        _ => PoolingMode::Mean,
    }
}

/// Extract [`EncoderArchMetadata`] from a Hugging Face encoder/reranker `config.json` (`L137.G.1`).
///
/// # Errors
/// Returns [`ArchError::ParseError`] if `config_json` is not a JSON object.
pub fn extract_encoder_metadata(
    arch_id: ArchId,
    config_json: &Value,
) -> Result<EncoderArchMetadata, ArchError> {
    let map = config_json
        .as_object()
        .ok_or_else(|| ArchError::ParseError {
            arch: arch_id,
            err: ERR_EXPECTED_JSON_OBJECT.to_owned(),
        })?;

    let causal = get_bool_opt(
        map,
        "causal",
        get_bool_opt(map, "is_decoder", false)
            && !get_bool_opt(map, "use_bidirectional_attention", true),
    );
    let mask_mode = AttentionMaskMode::from_causal_flag(causal);

    let default_pooling = map
        .get("pooling_mode")
        .or_else(|| map.get("pooler_type"))
        .and_then(Value::as_str)
        .and_then(PoolingMode::from_str_tag)
        .unwrap_or_else(|| default_pooling_for_encoder(arch_id));

    let l2_normalize = get_bool_opt(
        map,
        "normalize_embeddings",
        get_bool_opt(map, "l2_normalize", true),
    );

    let is_seq_cls_arch = map
        .get(flm_common::FIELD_ARCHITECTURES)
        .and_then(Value::as_array)
        .is_some_and(|arr| {
            arr.iter().filter_map(Value::as_str).any(|s| {
                s.contains("SequenceClassification")
                    || s.contains("Rerank")
                    || s.contains("CrossEncoder")
            })
        });

    let id2label_len = map
        .get("id2label")
        .and_then(Value::as_object)
        .map_or(0, serde_json::Map::len);
    let explicit_labels = parse_usize_opt(map, "num_labels").unwrap_or(id2label_len);
    let has_classifier_head =
        is_seq_cls_arch || explicit_labels > 0 || get_bool_opt(map, "has_classifier_head", false);
    let num_labels = if has_classifier_head {
        explicit_labels.max(1)
    } else {
        0
    };

    Ok(EncoderArchMetadata {
        arch: arch_id,
        causal,
        mask_mode,
        default_pooling,
        l2_normalize,
        num_labels,
        has_classifier_head,
    })
}

/// Build an executable [`BidirectionalEncoderModel`] directly from an encoder architecture adapter
/// and its `config.json` (`L137.G.1`).
///
/// # Errors
/// Returns [`ArchError`] if spec or metadata parsing fails.
pub fn build_encoder_model(
    adapter: &dyn Architecture,
    config_json: &Value,
) -> Result<BidirectionalEncoderModel, ArchError> {
    let spec = adapter.spec(config_json)?;
    let meta = extract_encoder_metadata(adapter.id(), config_json)?;
    BidirectionalEncoderModel::from_spec_with_options(
        &spec,
        meta.default_pooling,
        meta.l2_normalize,
        meta.num_labels,
        meta.causal,
    )
    .map_err(|err| ArchError::ParseError {
        arch: adapter.id(),
        err: err.to_string(),
    })
}

#[derive(Debug, Clone, Copy)]
struct EncoderSpecProfile {
    norm_kind: NormKind,
    act_kind: ActKind,
    is_moe: bool,
    has_rope: bool,
    default_rope_theta: f64,
}

fn parse_encoder_spec(
    arch_id: ArchId,
    config_json: &Value,
    profile: EncoderSpecProfile,
) -> Result<ModelSpec, ArchError> {
    let top_map = config_json
        .as_object()
        .ok_or_else(|| ArchError::ParseError {
            arch: arch_id,
            err: ERR_EXPECTED_JSON_OBJECT.to_owned(),
        })?;
    let map = top_map
        .get("text_config")
        .and_then(Value::as_object)
        .unwrap_or(top_map);

    let hidden_size = parse_usize_opt(map, "hidden_size")
        .or_else(|| parse_usize_opt(map, "d_model"))
        .or_else(|| parse_usize_opt(map, "n_embd"))
        .ok_or_else(|| ArchError::ParseError {
            arch: arch_id,
            err: "Missing required 'hidden_size', 'd_model', or 'n_embd'".to_owned(),
        })?;
    let num_hidden_layers = parse_usize_opt(map, "num_hidden_layers")
        .or_else(|| parse_usize_opt(map, "num_layers"))
        .or_else(|| parse_usize_opt(map, "n_layer"))
        .ok_or_else(|| ArchError::ParseError {
            arch: arch_id,
            err: "Missing required 'num_hidden_layers', 'num_layers', or 'n_layer'".to_owned(),
        })?;
    let vocab_size = parse_usize_opt(map, "vocab_size")
        .or_else(|| parse_usize_opt(top_map, "vocab_size"))
        .ok_or_else(|| ArchError::ParseError {
            arch: arch_id,
            err: "Missing required 'vocab_size'".to_owned(),
        })?;
    let max_position_embeddings = parse_usize_opt(map, "n_positions").unwrap_or_else(|| {
        extract_max_position_embeddings(map, Some(top_map), arch_id).unwrap_or(2048)
    });
    let tie_word_embeddings = get_bool_opt(map, "tie_word_embeddings", true);

    let dims = Dims {
        hidden_size,
        vocab_size,
        num_hidden_layers,
        max_position_embeddings,
        tie_word_embeddings,
    };

    let num_attention_heads = require_positive_usize_any(
        map,
        &["num_attention_heads", "num_heads", "n_head"],
        arch_id,
    )?;
    let num_key_value_heads = match parse_positive_usize_any(
        map,
        &["num_key_value_heads"],
        arch_id,
    )? {
        Some(kv) => {
            if !num_attention_heads.is_multiple_of(kv) {
                return Err(ArchError::ParseError {
                    arch: arch_id,
                    err: format!(
                        "'num_attention_heads' ({num_attention_heads}) must be divisible by 'num_key_value_heads' ({kv})"
                    ),
                });
            }
            kv
        }
        None => num_attention_heads,
    };
    let head_dim = if let Some(hd) = parse_positive_usize_any(map, &["head_dim", "d_kv"], arch_id)?
    {
        hd
    } else {
        if hidden_size < num_attention_heads || !hidden_size.is_multiple_of(num_attention_heads) {
            return Err(ArchError::ParseError {
                arch: arch_id,
                err: format!(
                    "'hidden_size' ({hidden_size}) must be divisible by 'num_attention_heads' ({num_attention_heads})"
                ),
            });
        }
        hidden_size.div_euclid(num_attention_heads)
    };
    let sliding_window =
        parse_positive_usize_any(map, &["sliding_window", "local_attention"], arch_id)?
            .map(WindowSize::new);
    let qkv_bias = get_bool_opt(map, "attention_bias", !profile.has_rope);

    let attn_cfg = AttentionSpec::Gqa(GqaSpec {
        q_heads: HeadCount::new(num_attention_heads),
        kv_heads: HeadCount::new(num_key_value_heads),
        head_dim,
        qkv_bias,
        qk_norm: if get_bool_opt(map, "qk_norm", false) {
            Some(profile.norm_kind)
        } else {
            None
        },
        sliding_window,
        logit_softcap: None,
        attn_output_gate: false,
        rope_mode: flm_common::GqaRopeMode::Rotary,
    });

    let intermediate =
        require_positive_usize_any(map, &["intermediate_size", "d_ff", "n_inner"], arch_id)?;

    let mlp_cfg = if profile.is_moe {
        let n_routed =
            require_positive_usize_any(map, &["num_experts", "num_local_experts"], arch_id)?;
        let top_k =
            require_positive_usize_any(map, &["moe_top_k", "num_experts_per_tok"], arch_id)?;
        if top_k > n_routed {
            return Err(ArchError::ParseError {
                arch: arch_id,
                err: format!("'moe_top_k' ({top_k}) cannot exceed routed experts ({n_routed})"),
            });
        }
        MlpSpec::Moe(MoeSpec {
            n_routed: ExpertCount::new(n_routed),
            top_k: ExpertCount::new(top_k),
            shared: None,
            intermediate,
            act: profile.act_kind,
            routing: flm_common::RoutingSpec::SoftmaxTopK(Box::new(SoftmaxTopKSpec {
                norm_topk: true,
            })),
            layout: ExpertLayout::Stacked,
        })
    } else {
        MlpSpec::Dense(DenseMlpSpec {
            intermediate,
            act: profile.act_kind,
        })
    };

    let mlp_kind = if profile.is_moe {
        MlpKind::Moe
    } else {
        MlpKind::Dense
    };
    let layers = (0..num_hidden_layers)
        .map(|idx| LayerPlan {
            layer_idx: LayerIdx::new(idx),
            attention: AttentionKind::Gqa,
            attn_cfg: CfgIdx::new(0),
            mlp: mlp_kind,
            mlp_cfg: CfgIdx::new(0),
        })
        .collect();

    let norm_eps = get_f64_opt(
        map,
        "layer_norm_eps",
        get_f64_opt(
            map,
            "layer_norm_epsilon",
            get_f64_opt(map, "rms_norm_eps", get_f64_opt(map, "norm_eps", 1e-5)),
        ),
    );
    let rope_theta = get_f64_opt(
        map,
        "rope_theta",
        get_f64_opt(map, "global_rope_theta", profile.default_rope_theta),
    );

    let residency = if profile.is_moe {
        ResidencyPolicy::StreamedExperts(StreamOptions::baseline())
    } else {
        ResidencyPolicy::Resident
    };

    Ok(ModelSpec {
        arch: arch_id,
        dims,
        layers,
        attn_cfgs: vec![attn_cfg],
        mlp_cfgs: vec![mlp_cfg],
        rope: RopeSpec {
            theta: rope_theta,
            style: RopeStyle::Neox,
            partial_rotary_factor: if profile.has_rope { 1.0 } else { 0.0 },
            scaling: RopeScaling::None,
        },
        norm: NormSpec {
            eps: norm_eps,
            kind: profile.norm_kind,
        },
        quant: extract_quant_scheme(config_json),
        residency,
        quirks: ArchQuirks::for_arch(arch_id),
    })
}

fn detect_encoder_by_tags(
    config_json: &Value,
    arch_tags: &[&str],
    model_types: &[&str],
) -> Detection {
    let Some(map) = config_json.as_object() else {
        return Detection::Reject(RejectReason::Custom(ERR_EXPECTED_JSON_OBJECT.to_owned()));
    };
    if let Some(archs) = config_json
        .get(flm_common::FIELD_ARCHITECTURES)
        .and_then(Value::as_array)
        .filter(|a| !a.is_empty())
    {
        let matched = archs
            .iter()
            .filter_map(Value::as_str)
            .any(|s| arch_tags.iter().any(|tag| s.eq_ignore_ascii_case(tag)));
        if matched {
            return Detection::Claim(Confidence::Exact);
        }
    }
    if let Some(mt) = map
        .get(flm_common::FIELD_MODEL_TYPE)
        .and_then(Value::as_str)
        && model_types.iter().any(|t| mt.eq_ignore_ascii_case(t))
    {
        return Detection::Claim(Confidence::Exact);
    }
    Detection::Reject(RejectReason::MismatchedArchitecture(format!(
        "Missing {arch_tags:?} or model_type in {model_types:?}"
    )))
}

macro_rules! define_encoder_adapter {
    (
        $struct_name:ident,
        $doc:expr,
        $arch_id:expr,
        $arch_tags:expr,
        $model_types:expr,
        $profile:expr
    ) => {
        #[doc = $doc]
        #[derive(Debug)]
        pub struct $struct_name;

        impl Architecture for $struct_name {
            fn id(&self) -> ArchId {
                $arch_id
            }

            fn detect(&self, config_json: &Value) -> Detection {
                detect_encoder_by_tags(config_json, $arch_tags, $model_types)
            }

            fn spec(&self, config_json: &Value) -> Result<ModelSpec, ArchError> {
                parse_encoder_spec(self.id(), config_json, $profile)
            }

            fn namer(&self) -> &dyn TensorNamer {
                &ENCODER_NAMER
            }
        }
    };
}

define_encoder_adapter!(
    BertArch,
    "`BERT` / `RoBERTa` / `XLM-RoBERTa` / `DeBERTa-v2` bidirectional encoder & reranker adapter (`L137.G.1`).",
    ARCH_ID_BERT,
    &[
        "BertModel",
        "BertForSequenceClassification",
        "BertForMaskedLM",
        "RobertaModel",
        "RobertaForSequenceClassification",
        "XLMRobertaModel",
        "XLMRobertaForSequenceClassification",
        "DebertaV2Model",
        "DebertaV2ForSequenceClassification"
    ],
    &["bert", "roberta", "xlm-roberta", "deberta-v2"],
    EncoderSpecProfile {
        norm_kind: NormKind::LayerNorm,
        act_kind: ActKind::Gelu,
        is_moe: false,
        has_rope: false,
        default_rope_theta: 10_000.0,
    }
);

define_encoder_adapter!(
    ModernBertArch,
    "`ModernBERT` bidirectional `RoPE` + `GeGLU` encoder & reranker adapter (`L137.G.1`).",
    ARCH_ID_MODERN_BERT,
    &[
        "ModernBertModel",
        "ModernBertForSequenceClassification",
        "ModernBertForMaskedLM"
    ],
    &["modernbert", "modern-bert", "modern_bert"],
    EncoderSpecProfile {
        norm_kind: NormKind::LayerNorm,
        act_kind: ActKind::Gelu,
        is_moe: false,
        has_rope: true,
        default_rope_theta: 160_000.0,
    }
);

define_encoder_adapter!(
    NomicBertArch,
    "`Nomic-BERT` (`nomic-embed-text-v1.5`) bidirectional `RoPE` + `SwiGLU` encoder adapter (`L137.G.1`).",
    ARCH_ID_NOMIC_BERT,
    &[
        "NomicBertModel",
        "BertNomicModel",
        "NomicBertForSequenceClassification"
    ],
    &["nomic_bert", "nomic-bert"],
    EncoderSpecProfile {
        norm_kind: NormKind::LayerNorm,
        act_kind: ActKind::Silu,
        is_moe: false,
        has_rope: true,
        default_rope_theta: 1_000.0,
    }
);

define_encoder_adapter!(
    NomicBertMoeArch,
    "`Nomic-BERT-MoE` (`nomic-embed-text-v2-moe`) sparse `MoE` bidirectional encoder adapter (`L137.G.1`).",
    ARCH_ID_NOMIC_BERT_MOE,
    &["NomicBertMoeModel", "NomicBertMoEModel"],
    &["nomic_bert_moe", "nomic-bert-moe"],
    EncoderSpecProfile {
        norm_kind: NormKind::LayerNorm,
        act_kind: ActKind::Silu,
        is_moe: true,
        has_rope: true,
        default_rope_theta: 1_000.0,
    }
);

define_encoder_adapter!(
    JinaBertV2Arch,
    "`Jina-BERT-v2` (`jina-embeddings-v2` / `jina-reranker-v2`) bidirectional encoder & reranker adapter (`L137.G.1`).",
    ARCH_ID_JINA_BERT_V2,
    &[
        "JinaBertModel",
        "JinaBertForSequenceClassification",
        "JinaBertForMaskedLM"
    ],
    &["jina_bert", "jina-bert-v2", "jina_bert_v2"],
    EncoderSpecProfile {
        norm_kind: NormKind::LayerNorm,
        act_kind: ActKind::Gelu,
        is_moe: false,
        has_rope: false,
        default_rope_theta: 10_000.0,
    }
);

define_encoder_adapter!(
    JinaBertV3Arch,
    "`Jina-BERT-v3` (`jina-embeddings-v3` / `jina-reranker-v3`) `RoPE` + `LoRA` task-adapter encoder (`L137.G.1`).",
    ARCH_ID_JINA_BERT_V3,
    &[
        "XLMRobertaLoRA",
        "XLMRobertaLoRAModel",
        "JinaBertV3Model",
        "JinaBertV3ForSequenceClassification"
    ],
    &["jina-bert-v3", "jina_bert_v3", "xlm-roberta-lora"],
    EncoderSpecProfile {
        norm_kind: NormKind::LayerNorm,
        act_kind: ActKind::Gelu,
        is_moe: false,
        has_rope: true,
        default_rope_theta: 20_000.0,
    }
);

define_encoder_adapter!(
    EuroBertArch,
    "`EuroBERT` (`RMSNorm` + `RoPE` + `SwiGLU`) multilingual bidirectional encoder adapter (`L137.G.1`).",
    ARCH_ID_EUROBERT,
    &[
        "EuroBertModel",
        "EuroBertForSequenceClassification",
        "EuroBertForMaskedLM"
    ],
    &["eurobert", "euro-bert"],
    EncoderSpecProfile {
        norm_kind: NormKind::RmsNorm,
        act_kind: ActKind::Silu,
        is_moe: false,
        has_rope: true,
        default_rope_theta: 250_000.0,
    }
);

define_encoder_adapter!(
    NeoBertArch,
    "`NeoBERT` (`RMSNorm` + `RoPE` + `SwiGLU`) next-generation bidirectional encoder adapter (`L137.G.1`).",
    ARCH_ID_NEO_BERT,
    &[
        "NeoBERT",
        "NeoBertModel",
        "NeoBertForSequenceClassification"
    ],
    &["neobert", "neo-bert", "neo_bert"],
    EncoderSpecProfile {
        norm_kind: NormKind::RmsNorm,
        act_kind: ActKind::Silu,
        is_moe: false,
        has_rope: true,
        default_rope_theta: 10_000.0,
    }
);

define_encoder_adapter!(
    GemmaEmbeddingArch,
    "`Gemma-Embedding` / `EmbeddingGemma` bidirectional `GemmaRmsNorm` encoder & reranker adapter (`L137.G.1`).",
    ARCH_ID_GEMMA_EMBEDDING,
    &[
        "GemmaEmbeddingModel",
        "Gemma2EmbeddingModel",
        "Gemma3TextEmbeddingModel",
        "GemmaForSequenceClassification",
        "Gemma2ForSequenceClassification"
    ],
    &[
        "gemma-embedding",
        "gemma_embedding",
        "embeddinggemma",
        "gemma_embed"
    ],
    EncoderSpecProfile {
        norm_kind: NormKind::GemmaRmsNorm,
        act_kind: ActKind::GeluTanh,
        is_moe: false,
        has_rope: true,
        default_rope_theta: 10_000.0,
    }
);

define_encoder_adapter!(
    LlamaEmbedArch,
    "`Llama-Embed` / `NV-Embed` bidirectional Llama encoder adapter (`L137.G.1`).",
    ARCH_ID_LLAMA_EMBED,
    &[
        "LlamaBidirectionalModel",
        "LlamaEmbeddingModel",
        "NVEmbedModel",
        "LlamaForSequenceClassification"
    ],
    &[
        "llama-embed",
        "llama_embed",
        "nv_embed",
        "llama_bidirectional"
    ],
    EncoderSpecProfile {
        norm_kind: NormKind::RmsNorm,
        act_kind: ActKind::Silu,
        is_moe: false,
        has_rope: true,
        default_rope_theta: 500_000.0,
    }
);

define_encoder_adapter!(
    T5EncoderArch,
    "`T5Encoder` / `UMT5Encoder` (`RMSNorm` + `GeGLU`) bidirectional encoder adapter (`L137.G.1`).",
    ARCH_ID_T5_ENCODER,
    &["T5EncoderModel", "UMT5EncoderModel", "MT5EncoderModel"],
    &["t5encoder", "t5_encoder", "umt5_encoder"],
    EncoderSpecProfile {
        norm_kind: NormKind::RmsNorm,
        act_kind: ActKind::Gelu,
        is_moe: false,
        has_rope: false,
        default_rope_theta: 10_000.0,
    }
);

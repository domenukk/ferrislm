//! Dec-2026 trending model architecture adapters (`Track L208.C`):
//! - `FlungArch` (`black-forest-labs/flung-8b`, `model_type = "flung"`, `FlungModel`)
//! - `NeoChatArch` (`sensenova/SenseNova-U1.6-8B-MoT`, `model_type = "neo_chat"`, `NEOChatModel`)
//! - `Qwen3TtsArch` (`Qwen/Qwen3-TTS-12Hz-{0.6B,1.7B}`, `model_type = "qwen3_tts"`)
//! - `UltravoxArch` (`salesforce-sovereign-intelligence/SOV-Omni-1-Mini`, `model_type = "ultravox"`)

use flm_common::{
    ActKind, ArchId, ArchQuirks, AttentionKind, AttentionSpec, CfgIdx, DenseMlpSpec, Dims,
    GqaRopeMode, GqaSpec, HeadCount, LayerIdx, LayerPlan, MlpKind, MlpSpec, ModelSpec, NormKind,
    NormSpec, ResidencyPolicy, RopeScaling, RopeSpec, RopeStyle,
    sampling::f64_to_f32_lossy,
    spec::{
        FULL_ROTARY_FACTOR, FlungExtensionSpec, FlungInputNorm, FlungMlpType,
        Qwen3TtsExtensionSpec, UltravoxExtensionSpec, parse_hf_rope,
    },
};
use serde_json::Value;

use crate::{
    arch::{
        helpers::{
            extract_max_position_embeddings, extract_quant_scheme, extract_strict_gqa_heads,
            get_bool_opt, get_f64_opt, get_usize_opt, parse_positive_usize_any,
            require_positive_usize,
        },
        llama::namer::LLAMA_NAMER,
        namer::TensorNamer,
        qwen::namer::QWEN_NAMER,
        registry::{
            ArchError, ArchRegistry, Architecture, Confidence, Detection, ERR_EXPECTED_JSON_OBJECT,
            RejectReason,
        },
    },
    modules::flung::flung_mlp_hidden_dim,
};

const DEFAULT_FLUNG_SWIGLU_MULT: f64 = 8.0 / 3.0;
const DEFAULT_FLUNG_MLP_RATIO: usize = 4;
const DEFAULT_FLUNG_EMBED_SCALE: f32 = 1.0;
const DEFAULT_FLUNG_TIME_DIM: usize = 256;
const DEFAULT_FLUNG_MAX_POS: usize = 32_768;
const DEFAULT_ROPE_THETA: f64 = 10_000.0;
const DEFAULT_QWEN_ROPE_THETA: f64 = 1_000_000.0;
const DEFAULT_RMS_EPS: f64 = 1e-6;
const DEFAULT_TTS_CODE_GROUPS: usize = 16;
const DEFAULT_ULTRAVOX_STACK_FACTOR: usize = 8;

/// Architecture adapter for `black-forest-labs/flung-8b` (`model_type = "flung"`, `FlungModel`).
#[derive(Debug, Clone, Copy, Default)]
pub struct FlungArch;

impl Architecture for FlungArch {
    fn id(&self) -> ArchId {
        ArchId::FLUNG
    }

    fn detect(&self, config_json: &Value) -> Detection {
        let Some(map) = config_json.as_object() else {
            return Detection::Reject(RejectReason::Custom(ERR_EXPECTED_JSON_OBJECT.to_owned()));
        };
        if let Some(archs) = map
            .get(flm_common::FIELD_ARCHITECTURES)
            .and_then(Value::as_array)
            && archs
                .iter()
                .filter_map(Value::as_str)
                .any(|a| a.eq_ignore_ascii_case("FlungModel"))
        {
            return Detection::Claim(Confidence::Exact);
        }
        if map
            .get(flm_common::FIELD_MODEL_TYPE)
            .and_then(Value::as_str)
            .is_some_and(|mt| mt.eq_ignore_ascii_case("flung"))
        {
            return Detection::Claim(Confidence::Exact);
        }
        Detection::Reject(RejectReason::MismatchedArchitecture(
            "Not a FlungModel config".to_owned(),
        ))
    }

    fn spec(&self, config_json: &Value) -> Result<ModelSpec, ArchError> {
        let arch = self.id();
        let map = config_json
            .as_object()
            .ok_or_else(|| ArchError::ParseError {
                arch,
                err: ERR_EXPECTED_JSON_OBJECT.to_owned(),
            })?;
        let d_model = require_positive_usize(map, "d_model", arch)?;
        let depth = require_positive_usize(map, "depth", arch)?;
        let n_heads = require_positive_usize(map, "n_heads", arch)?;
        let vocab_size = require_positive_usize(map, flm_common::FIELD_VOCAB_SIZE, arch)?;
        if !d_model.is_multiple_of(n_heads) {
            return Err(ArchError::ParseError {
                arch,
                err: format!("Flung d_model ({d_model}) must be divisible by n_heads ({n_heads})"),
            });
        }
        let head_dim = d_model.div_euclid(n_heads);
        if !head_dim.is_multiple_of(2) {
            return Err(ArchError::ParseError {
                arch,
                err: format!("Flung head_dim ({head_dim}) must be even"),
            });
        }
        let mlp_type = match map.get("mlp_type").and_then(Value::as_str) {
            None | Some("swiglu") => FlungMlpType::Swiglu,
            Some("gelu") => FlungMlpType::Gelu,
            Some(other) => {
                return Err(ArchError::UnsupportedFeature {
                    arch,
                    feature: "mlp_type".to_owned(),
                    value: other.to_owned(),
                });
            }
        };
        let input_norm = match map.get("input_norm").and_then(Value::as_str) {
            None | Some("none") => FlungInputNorm::None,
            Some("layernorm") => FlungInputNorm::LayerNorm,
            Some("rmsnorm") => FlungInputNorm::RmsNorm,
            Some(other) => {
                return Err(ArchError::UnsupportedFeature {
                    arch,
                    feature: "input_norm".to_owned(),
                    value: other.to_owned(),
                });
            }
        };
        let swiglu_mult = get_f64_opt(map, "swiglu_mult", DEFAULT_FLUNG_SWIGLU_MULT);
        let mlp_ratio =
            parse_positive_usize_any(map, &["mlp_ratio"], arch)?.unwrap_or(DEFAULT_FLUNG_MLP_RATIO);
        let embed_rep_dim =
            parse_positive_usize_any(map, &["embed_rep_dim"], arch)?.unwrap_or(d_model);
        let embed_scale = f64_to_f32_lossy(
            get_f64_opt(map, "embed_scale", f64::from(DEFAULT_FLUNG_EMBED_SCALE)),
            DEFAULT_FLUNG_EMBED_SCALE,
        );
        let time_embed_dim = parse_positive_usize_any(map, &["time_embed_dim"], arch)?
            .unwrap_or(DEFAULT_FLUNG_TIME_DIM);
        let flow_map = get_bool_opt(map, "flow_map", true);
        let self_conditioning = get_bool_opt(map, "self_conditioning", true);
        let linear_bias = get_bool_opt(map, "linear_bias", false);
        let rope_theta = get_f64_opt(map, flm_common::spec::FIELD_ROPE_THETA, DEFAULT_ROPE_THETA);

        let flung_spec = FlungExtensionSpec {
            d_model,
            depth,
            n_heads,
            mlp_type,
            swiglu_mult,
            mlp_ratio,
            embed_rep_dim,
            embed_scale,
            time_embed_dim,
            flow_map,
            self_conditioning,
            input_norm,
            linear_bias,
        };
        let mlp_inter = flung_mlp_hidden_dim(&flung_spec);
        let mut quirks = ArchQuirks::for_arch(arch);
        quirks.extensions_mut().flung = Some(flung_spec);

        let layers = (0..depth)
            .map(|l| {
                LayerPlan::new(
                    LayerIdx::new(l),
                    AttentionKind::Gqa,
                    CfgIdx::new(0),
                    MlpKind::Dense,
                    CfgIdx::new(0),
                )
            })
            .collect();
        Ok(ModelSpec {
            arch,
            dims: Dims {
                hidden_size: d_model,
                vocab_size,
                num_hidden_layers: depth,
                max_position_embeddings: DEFAULT_FLUNG_MAX_POS,
                tie_word_embeddings: get_bool_opt(
                    map,
                    flm_common::FIELD_TIE_WORD_EMBEDDINGS,
                    false,
                ),
            },
            layers,
            attn_cfgs: vec![AttentionSpec::Gqa(GqaSpec {
                q_heads: HeadCount::new(n_heads),
                kv_heads: HeadCount::new(n_heads),
                head_dim,
                qkv_bias: linear_bias,
                qk_norm: Some(NormKind::RmsNorm),
                sliding_window: None,
                logit_softcap: None,
                attn_output_gate: false,
                rope_mode: GqaRopeMode::Rotary,
            })],
            mlp_cfgs: vec![MlpSpec::Dense(DenseMlpSpec {
                intermediate: mlp_inter,
                act: match mlp_type {
                    FlungMlpType::Swiglu => ActKind::Swiglu,
                    FlungMlpType::Gelu => ActKind::Gelu,
                },
            })],
            rope: RopeSpec {
                theta: rope_theta,
                style: RopeStyle::Interleaved,
                partial_rotary_factor: FULL_ROTARY_FACTOR,
                scaling: RopeScaling::None,
            },
            norm: NormSpec {
                eps: DEFAULT_RMS_EPS,
                kind: NormKind::RmsNorm,
            },
            quant: extract_quant_scheme(config_json),
            residency: ResidencyPolicy::Resident,
            quirks,
        })
    }

    fn namer(&self) -> &dyn TensorNamer {
        &LLAMA_NAMER
    }
}

/// Architecture adapter for `sensenova/SenseNova-U1.6-8B-MoT` (`model_type = "neo_chat"`).
///
/// Unpacks nested `llm_config` (`qwen3` text backbone) while cleanly ignoring sibling
/// `*_mot_gen` and `fm_modules.*` image-generation tensors during LLM forward.
#[derive(Debug, Clone, Copy, Default)]
pub struct NeoChatArch;

impl Architecture for NeoChatArch {
    fn id(&self) -> ArchId {
        ArchId::NEO_CHAT
    }

    fn detect(&self, config_json: &Value) -> Detection {
        let Some(map) = config_json.as_object() else {
            return Detection::Reject(RejectReason::Custom(ERR_EXPECTED_JSON_OBJECT.to_owned()));
        };
        if let Some(archs) = map
            .get(flm_common::FIELD_ARCHITECTURES)
            .and_then(Value::as_array)
            && archs.iter().filter_map(Value::as_str).any(|a| {
                a.eq_ignore_ascii_case("NEOChatModel")
                    || a.eq_ignore_ascii_case("NeoChatForConditionalGeneration")
                    || a.eq_ignore_ascii_case("SenseNovaU16MotForConditionalGeneration")
            })
        {
            return Detection::Claim(Confidence::Exact);
        }
        if map
            .get(flm_common::FIELD_MODEL_TYPE)
            .and_then(Value::as_str)
            .is_some_and(|mt| mt.eq_ignore_ascii_case("neo_chat"))
        {
            return Detection::Claim(Confidence::Exact);
        }
        Detection::Reject(RejectReason::MismatchedArchitecture(
            "Not a NEOChatModel config".to_owned(),
        ))
    }

    fn spec(&self, config_json: &Value) -> Result<ModelSpec, ArchError> {
        let arch = self.id();
        let top = config_json
            .as_object()
            .ok_or_else(|| ArchError::ParseError {
                arch,
                err: ERR_EXPECTED_JSON_OBJECT.to_owned(),
            })?;
        let llm_map = top
            .get("llm_config")
            .and_then(Value::as_object)
            .or_else(|| top.get("text_config").and_then(Value::as_object))
            .ok_or_else(|| ArchError::ParseError {
                arch,
                err: "NEOChatModel requires nested 'llm_config' (or 'text_config')".to_owned(),
            })?;
        let hidden_size = require_positive_usize(llm_map, flm_common::FIELD_HIDDEN_SIZE, arch)?;
        let num_hidden_layers =
            require_positive_usize(llm_map, flm_common::FIELD_NUM_HIDDEN_LAYERS, arch)?;
        let vocab_size = require_positive_usize(llm_map, flm_common::FIELD_VOCAB_SIZE, arch)?;
        let intermediate_size =
            require_positive_usize(llm_map, flm_common::FIELD_INTERMEDIATE_SIZE, arch)?;
        let max_position_embeddings = extract_max_position_embeddings(llm_map, Some(top), arch)?;
        let tie_word_embeddings = get_bool_opt(
            llm_map,
            flm_common::FIELD_TIE_WORD_EMBEDDINGS,
            get_bool_opt(top, flm_common::FIELD_TIE_WORD_EMBEDDINGS, false),
        );
        let (q_heads, kv_heads, head_dim) = extract_strict_gqa_heads(llm_map, hidden_size, arch)?;
        let qkv_bias = get_bool_opt(llm_map, "attention_bias", false);
        let rope = parse_hf_rope(
            llm_map,
            RopeStyle::Neox,
            max_position_embeddings,
            Some(DEFAULT_QWEN_ROPE_THETA),
        )
        .map_err(|err| ArchError::ParseError {
            arch,
            err: err.to_string(),
        })?;
        let layers = (0..num_hidden_layers)
            .map(|l| {
                LayerPlan::new(
                    LayerIdx::new(l),
                    AttentionKind::Gqa,
                    CfgIdx::new(0),
                    MlpKind::Dense,
                    CfgIdx::new(0),
                )
            })
            .collect();
        Ok(ModelSpec {
            arch,
            dims: Dims {
                hidden_size,
                vocab_size,
                num_hidden_layers,
                max_position_embeddings,
                tie_word_embeddings,
            },
            layers,
            attn_cfgs: vec![AttentionSpec::Gqa(GqaSpec {
                q_heads: HeadCount::new(q_heads),
                kv_heads: HeadCount::new(kv_heads),
                head_dim,
                qkv_bias,
                qk_norm: Some(NormKind::RmsNorm),
                sliding_window: None,
                logit_softcap: None,
                attn_output_gate: false,
                rope_mode: GqaRopeMode::Rotary,
            })],
            mlp_cfgs: vec![MlpSpec::Dense(DenseMlpSpec {
                intermediate: intermediate_size,
                act: ActKind::Silu,
            })],
            rope,
            norm: NormSpec {
                eps: get_f64_opt(llm_map, flm_common::FIELD_RMS_NORM_EPS, DEFAULT_RMS_EPS),
                kind: NormKind::RmsNorm,
            },
            quant: extract_quant_scheme(config_json),
            residency: ResidencyPolicy::Resident,
            quirks: ArchQuirks::for_arch(arch),
        })
    }

    fn namer(&self) -> &dyn TensorNamer {
        &QWEN_NAMER
    }
}

/// Architecture adapter for `Qwen/Qwen3-TTS-12Hz-{0.6B,1.7B}` (`model_type = "qwen3_tts"`,
/// `Qwen3TTSForConditionalGeneration`), unpacking `talker_config` and nested `code_predictor_config`.
#[derive(Debug, Clone, Copy, Default)]
pub struct Qwen3TtsArch;

impl Architecture for Qwen3TtsArch {
    fn id(&self) -> ArchId {
        ArchId::QWEN3_TTS
    }

    fn detect(&self, config_json: &Value) -> Detection {
        let Some(map) = config_json.as_object() else {
            return Detection::Reject(RejectReason::Custom(ERR_EXPECTED_JSON_OBJECT.to_owned()));
        };
        if let Some(archs) = map
            .get(flm_common::FIELD_ARCHITECTURES)
            .and_then(Value::as_array)
            && archs.iter().filter_map(Value::as_str).any(|a| {
                a.eq_ignore_ascii_case("Qwen3TTSForConditionalGeneration")
                    || a.eq_ignore_ascii_case("Qwen3TtsForConditionalGeneration")
            })
        {
            return Detection::Claim(Confidence::Exact);
        }
        if map
            .get(flm_common::FIELD_MODEL_TYPE)
            .and_then(Value::as_str)
            .is_some_and(|mt| mt.eq_ignore_ascii_case("qwen3_tts"))
        {
            return Detection::Claim(Confidence::Exact);
        }
        Detection::Reject(RejectReason::MismatchedArchitecture(
            "Not a Qwen3TTS config".to_owned(),
        ))
    }

    fn spec(&self, config_json: &Value) -> Result<ModelSpec, ArchError> {
        let arch = self.id();
        let top = config_json
            .as_object()
            .ok_or_else(|| ArchError::ParseError {
                arch,
                err: ERR_EXPECTED_JSON_OBJECT.to_owned(),
            })?;
        let talker = top
            .get("talker_config")
            .and_then(Value::as_object)
            .ok_or_else(|| ArchError::ParseError {
                arch,
                err: "Qwen3TTS requires nested 'talker_config'".to_owned(),
            })?;
        let hidden_size = require_positive_usize(talker, flm_common::FIELD_HIDDEN_SIZE, arch)?;
        let num_hidden_layers =
            require_positive_usize(talker, flm_common::FIELD_NUM_HIDDEN_LAYERS, arch)?;
        let vocab_size = require_positive_usize(talker, flm_common::FIELD_VOCAB_SIZE, arch)?;
        let intermediate_size =
            require_positive_usize(talker, flm_common::FIELD_INTERMEDIATE_SIZE, arch)?;
        let max_position_embeddings = extract_max_position_embeddings(talker, Some(top), arch)?;
        let tie_word_embeddings =
            get_bool_opt(talker, flm_common::FIELD_TIE_WORD_EMBEDDINGS, false);
        let (q_heads, kv_heads, head_dim) = extract_strict_gqa_heads(talker, hidden_size, arch)?;
        let rope = parse_hf_rope(
            talker,
            RopeStyle::Neox,
            max_position_embeddings,
            Some(DEFAULT_QWEN_ROPE_THETA),
        )
        .map_err(|err| ArchError::ParseError {
            arch,
            err: err.to_string(),
        })?;
        let num_code_groups = parse_positive_usize_any(talker, &["num_code_groups"], arch)?
            .unwrap_or(DEFAULT_TTS_CODE_GROUPS);
        let text_vocab_size =
            parse_positive_usize_any(talker, &["text_vocab_size"], arch)?.unwrap_or(vocab_size);
        let text_hidden_size =
            parse_positive_usize_any(talker, &["text_hidden_size"], arch)?.unwrap_or(hidden_size);

        let cp = talker
            .get("code_predictor_config")
            .and_then(Value::as_object);
        let (
            cp_layers,
            cp_hidden,
            cp_inter,
            cp_q_heads,
            cp_kv_heads,
            cp_head_dim,
            cp_vocab,
            cp_theta,
            cp_eps,
        ) = if let Some(cp_map) = cp {
            let h = parse_positive_usize_any(cp_map, &[flm_common::FIELD_HIDDEN_SIZE], arch)?
                .unwrap_or(hidden_size);
            let qh =
                parse_positive_usize_any(cp_map, &[flm_common::FIELD_NUM_ATTENTION_HEADS], arch)?
                    .unwrap_or(q_heads);
            let kvh =
                parse_positive_usize_any(cp_map, &[flm_common::FIELD_NUM_KEY_VALUE_HEADS], arch)?
                    .unwrap_or(kv_heads);
            let hd = parse_positive_usize_any(cp_map, &[flm_common::FIELD_HEAD_DIM], arch)?
                .unwrap_or(head_dim);
            (
                get_usize_opt(cp_map, flm_common::FIELD_NUM_HIDDEN_LAYERS, 0),
                h,
                parse_positive_usize_any(cp_map, &[flm_common::FIELD_INTERMEDIATE_SIZE], arch)?
                    .unwrap_or(intermediate_size),
                qh,
                kvh,
                hd,
                parse_positive_usize_any(cp_map, &[flm_common::FIELD_VOCAB_SIZE], arch)?
                    .unwrap_or(2048),
                get_f64_opt(
                    cp_map,
                    flm_common::spec::FIELD_ROPE_THETA,
                    DEFAULT_QWEN_ROPE_THETA,
                ),
                get_f64_opt(cp_map, flm_common::FIELD_RMS_NORM_EPS, DEFAULT_RMS_EPS),
            )
        } else {
            (
                0,
                hidden_size,
                intermediate_size,
                q_heads,
                kv_heads,
                head_dim,
                2048,
                DEFAULT_QWEN_ROPE_THETA,
                DEFAULT_RMS_EPS,
            )
        };

        let mut quirks = ArchQuirks::for_arch(arch);
        quirks.extensions_mut().qwen3_tts = Some(Qwen3TtsExtensionSpec {
            num_code_groups,
            codec_vocab_size: vocab_size,
            text_vocab_size,
            text_hidden_size,
            code_predictor_layers: cp_layers,
            code_predictor_hidden_size: cp_hidden,
            code_predictor_intermediate_size: cp_inter,
            code_predictor_num_heads: cp_q_heads,
            code_predictor_num_kv_heads: cp_kv_heads,
            code_predictor_head_dim: cp_head_dim,
            code_predictor_vocab_size: cp_vocab,
            code_predictor_rope_theta: cp_theta,
            code_predictor_rms_norm_eps: cp_eps,
        });

        let layers = (0..num_hidden_layers)
            .map(|l| {
                LayerPlan::new(
                    LayerIdx::new(l),
                    AttentionKind::Gqa,
                    CfgIdx::new(0),
                    MlpKind::Dense,
                    CfgIdx::new(0),
                )
            })
            .collect();
        Ok(ModelSpec {
            arch,
            dims: Dims {
                hidden_size,
                vocab_size,
                num_hidden_layers,
                max_position_embeddings,
                tie_word_embeddings,
            },
            layers,
            attn_cfgs: vec![AttentionSpec::Gqa(GqaSpec {
                q_heads: HeadCount::new(q_heads),
                kv_heads: HeadCount::new(kv_heads),
                head_dim,
                qkv_bias: get_bool_opt(talker, "attention_bias", false),
                qk_norm: Some(NormKind::RmsNorm),
                sliding_window: None,
                logit_softcap: None,
                attn_output_gate: false,
                rope_mode: GqaRopeMode::Rotary,
            })],
            mlp_cfgs: vec![MlpSpec::Dense(DenseMlpSpec {
                intermediate: intermediate_size,
                act: ActKind::Silu,
            })],
            rope,
            norm: NormSpec {
                eps: get_f64_opt(talker, flm_common::FIELD_RMS_NORM_EPS, DEFAULT_RMS_EPS),
                kind: NormKind::RmsNorm,
            },
            quant: extract_quant_scheme(config_json),
            residency: ResidencyPolicy::Resident,
            quirks,
        })
    }

    fn namer(&self) -> &dyn TensorNamer {
        &QWEN_NAMER
    }
}

/// Architecture adapter for `UltravoxModel` (`salesforce-sovereign-intelligence/SOV-Omni-1-Mini`).
///
/// Unpacks `text_config` across nested Gemma / Gemma4 / Llama / Qwen text backbones alongside
/// `audio_token_index` and `stack_factor`.
#[derive(Debug, Clone, Copy, Default)]
pub struct UltravoxArch;

impl Architecture for UltravoxArch {
    fn id(&self) -> ArchId {
        ArchId::ULTRAVOX
    }

    fn detect(&self, config_json: &Value) -> Detection {
        let Some(map) = config_json.as_object() else {
            return Detection::Reject(RejectReason::Custom(ERR_EXPECTED_JSON_OBJECT.to_owned()));
        };
        if let Some(archs) = map
            .get(flm_common::FIELD_ARCHITECTURES)
            .and_then(Value::as_array)
            && archs
                .iter()
                .filter_map(Value::as_str)
                .any(|a| a.eq_ignore_ascii_case("UltravoxModel"))
        {
            return Detection::Claim(Confidence::Exact);
        }
        if map
            .get(flm_common::FIELD_MODEL_TYPE)
            .and_then(Value::as_str)
            .is_some_and(|mt| mt.eq_ignore_ascii_case("ultravox"))
        {
            return Detection::Claim(Confidence::Exact);
        }
        Detection::Reject(RejectReason::MismatchedArchitecture(
            "Not an UltravoxModel config".to_owned(),
        ))
    }

    fn spec(&self, config_json: &Value) -> Result<ModelSpec, ArchError> {
        let arch = self.id();
        let top = config_json
            .as_object()
            .ok_or_else(|| ArchError::ParseError {
                arch,
                err: ERR_EXPECTED_JSON_OBJECT.to_owned(),
            })?;
        let text_val = top
            .get("text_config")
            .ok_or_else(|| ArchError::ParseError {
                arch,
                err: "UltravoxModel requires nested 'text_config'".to_owned(),
            })?;
        let inner_adapter = ArchRegistry::resolve(None, text_val)?;
        let mut inner_spec = inner_adapter.spec(text_val)?;
        let audio_token_index = top
            .get("audio_token_index")
            .and_then(Value::as_u64)
            .map(|v| {
                u32::try_from(v).map_err(|e| ArchError::ParseError {
                    arch,
                    err: format!("'audio_token_index' overflow: {e}"),
                })
            })
            .transpose()?;
        let stack_factor = parse_positive_usize_any(top, &["stack_factor"], arch)?
            .unwrap_or(DEFAULT_ULTRAVOX_STACK_FACTOR);
        inner_spec.quirks.extensions_mut().ultravox = Some(UltravoxExtensionSpec {
            audio_token_index,
            stack_factor,
        });
        inner_spec.arch = arch;
        Ok(inner_spec)
    }

    fn namer(&self) -> &dyn TensorNamer {
        &LLAMA_NAMER
    }
}

//! Looped transformer architecture adapters (`Track L198.B`).
//!
//! Supports `thinkingmachines/Inkling-2-Mini` (`inkling2_loop`, zero-`RoPE` `NoPE` + `FLMIKV1`
//! cartridge-eligible) and `sensenova/SenseNova-Loop-9B` (`sensenova_loop`).

pub mod config;
pub mod constants;
pub mod namer;
mod parse;
pub mod sensenova;

pub use config::{
    ARCH_ID_INKLING2_LOOP, ARCH_ID_SENSENOVA_LOOP, ARCH_TAG_INKLING2_LOOP,
    ARCH_TAG_INKLING2_LOOP_CAUSAL, ARCH_TAG_SENSENOVA_LOOP, ARCH_TAG_SENSENOVA_LOOP_CAUSAL,
    AttnResConfig, DEFAULT_INKLING_ROUTE_SCALE, DEFAULT_LOG_SCALING_ALPHA,
    DEFAULT_LOG_SCALING_N_FLOOR, DEFAULT_LOOP_RMS_NORM_EPS, DEFAULT_NOPE_PLACEHOLDER_ROPE_THETA,
    DEFAULT_SCONV_KERNEL_SIZE, DEFAULT_SENSENOVA_FULL_ATTN_INTERVAL, DEFAULT_SENSENOVA_ROPE_THETA,
    GGUF_ARCH_INKLING2_LOOP, GGUF_ARCH_SENSENOVA_LOOP, GGUF_KEY_ATTN_RES_BLOCK_SIZE,
    GGUF_KEY_BLOCK_COUNT, GGUF_KEY_CONTEXT_LENGTH, GGUF_KEY_EMBEDDING_LENGTH,
    GGUF_KEY_EXPERT_COUNT, GGUF_KEY_EXPERT_FEED_FORWARD_LENGTH, GGUF_KEY_EXPERT_USED_COUNT,
    GGUF_KEY_EXPERT_WEIGHTS_SCALE, GGUF_KEY_FEED_FORWARD_LENGTH, GGUF_KEY_FINAL_LOGIT_SOFTCAPPING,
    GGUF_KEY_GENERAL_ARCHITECTURE, GGUF_KEY_GENERAL_VOCAB_SIZE, GGUF_KEY_HEAD_COUNT,
    GGUF_KEY_HEAD_COUNT_KV, GGUF_KEY_KEY_LENGTH, GGUF_KEY_LOG_SCALE_ALPHA,
    GGUF_KEY_LOG_SCALE_FLOOR, GGUF_KEY_LOOP_COUNT, GGUF_KEY_LOOP_END, GGUF_KEY_LOOP_GATE_RANK,
    GGUF_KEY_LOOP_START, GGUF_KEY_LOOP_VARYING, GGUF_KEY_QK_CLIP, GGUF_KEY_RELATIVE_CLIP,
    GGUF_KEY_RELATIVE_EXTENT, GGUF_KEY_RELATIVE_LENGTH, GGUF_KEY_RMS_EPSILON,
    GGUF_KEY_ROPE_DIMENSION_COUNT, GGUF_KEY_SHORTCONV_L_CACHE, GGUF_KEY_SITU_BETA,
    GGUF_KEY_SITU_LINEAR_BETA, GGUF_KEY_SLIDING_WINDOW, GGUF_KEY_TOKENIZER_TOKENS,
    GGUF_KEY_VOCAB_SIZE, InklingLoopConfig, KEY_ARCHITECTURES, KEY_ATTN_RES,
    KEY_ATTN_RES_NORMALIZE_VALUES, KEY_CORE_END, KEY_CORE_START, KEY_D_REL,
    KEY_FINAL_LOGIT_SOFTCAPPING, KEY_GATE_RANK, KEY_HEAD_DIM, KEY_HIDDEN_SIZE,
    KEY_INTERMEDIATE_SIZE, KEY_IS_VARLOOP, KEY_LOCAL_LAYER_IDS, KEY_LOG_SCALING_ALPHA,
    KEY_LOG_SCALING_N_FLOOR, KEY_LOOP_CONFIG, KEY_LOOP_SETTINGS, KEY_MAX_POSITION_EMBEDDINGS,
    KEY_MHC, KEY_MLP_GATE_SOFTCAP, KEY_MLP_UP_SOFTCAP, KEY_MODEL_MAX_LENGTH, KEY_MODEL_TYPE,
    KEY_N_LAYERS_PER_ATTN_RES_BLOCK, KEY_N_ROUTED_EXPERTS, KEY_N_SHARED_EXPERTS,
    KEY_NUM_ATTENTION_HEADS, KEY_NUM_EXPERTS_PER_TOK, KEY_NUM_HIDDEN_LAYERS,
    KEY_NUM_KEY_VALUE_HEADS, KEY_NUM_PASSES, KEY_O_BIAS, KEY_Q_BIAS, KEY_QK_L2_CLIP_THRESHOLD,
    KEY_REL_EXTENT, KEY_REL_L2_CLIP_THRESHOLD, KEY_RMS_NORM_EPS, KEY_ROUTE_SCALE,
    KEY_SCONV_KERNEL_SIZE, KEY_SLIDING_WINDOW_SIZE, KEY_SWA_HEAD_DIM, KEY_SWA_NUM_ATTENTION_HEADS,
    KEY_SWA_NUM_KEY_VALUE_HEADS, KEY_TEXT_CONFIG, KEY_USE_GATE_BIAS, KEY_USE_VALUE_NORM_NO_GAMMA,
    KEY_VOCAB_SIZE, LogicalLayerMapping, LoopRegion, LoopSchedule, MAX_LOOP_PASSES, MIN_GATE_RANK,
    MIN_LOOP_PASSES, MODEL_TYPE_INKLING2_LOOP, MODEL_TYPE_INKLING2_LOOP_TEXT,
    MODEL_TYPE_INKLING2_VISION, MODEL_TYPE_QWEN3_5_TEXT, MODEL_TYPE_QWEN3_5_VISION,
    MODEL_TYPE_SENSENOVA_LOOP, MhcConfig, SENSENOVA_SCALAR_GATE_RANK, SenseNovaLayerKind,
    SenseNovaLoopConfig,
};
use flm_common::{ArchId, ModelSpec};
pub use namer::{
    INKLING_NAMER, InklingControllerTarget, InklingExtraTensorRole, InklingNamer,
    SENSENOVA_LOOP_NAMER, SenseNovaLoopExtraRole, SenseNovaLoopNamer,
};
use serde_json::Value;

use crate::arch::{
    namer::TensorNamer,
    registry::{
        ArchError, Architecture, Confidence, Detection, ERR_EXPECTED_JSON_OBJECT, RejectReason,
    },
};

const INKLING_ARCH_TAGS: &[&str] = &[ARCH_TAG_INKLING2_LOOP, ARCH_TAG_INKLING2_LOOP_CAUSAL];
const INKLING_MODEL_TYPES: &[&str] = &[MODEL_TYPE_INKLING2_LOOP, MODEL_TYPE_INKLING2_LOOP_TEXT];
const SENSENOVA_ARCH_TAGS: &[&str] = &[ARCH_TAG_SENSENOVA_LOOP, ARCH_TAG_SENSENOVA_LOOP_CAUSAL];
const SENSENOVA_MODEL_TYPES: &[&str] = &[MODEL_TYPE_SENSENOVA_LOOP];

fn detect_by_tags_or_model_type(
    config_json: &Value,
    arch_tags: &[&str],
    model_types: &[&str],
    missing_reason: &str,
) -> Detection {
    let Some(map) = config_json.as_object() else {
        return Detection::Reject(RejectReason::Custom(ERR_EXPECTED_JSON_OBJECT.to_owned()));
    };
    if let Some(archs) = map
        .get(KEY_ARCHITECTURES)
        .and_then(Value::as_array)
        .filter(|arr| !arr.is_empty())
    {
        let matched = archs.iter().filter_map(Value::as_str).any(|tag| {
            arch_tags
                .iter()
                .any(|&known| tag.eq_ignore_ascii_case(known))
        });
        if matched {
            return Detection::Claim(Confidence::Exact);
        }
        return Detection::Reject(RejectReason::MismatchedArchitecture(
            missing_reason.to_owned(),
        ));
    }
    if let Some(mt) = map.get(KEY_MODEL_TYPE).and_then(Value::as_str)
        && model_types
            .iter()
            .any(|&known| mt.eq_ignore_ascii_case(known))
    {
        return Detection::Claim(Confidence::Exact);
    }
    Detection::Reject(RejectReason::MismatchedArchitecture(
        missing_reason.to_owned(),
    ))
}

/// Architecture adapter for `thinkingmachines/Inkling-2-Mini` (`inkling2_loop`).
#[derive(Debug, Clone, Copy, Default)]
pub struct InklingLoopArch;

impl Architecture for InklingLoopArch {
    fn id(&self) -> ArchId {
        ARCH_ID_INKLING2_LOOP
    }

    fn detect(&self, config_json: &Value) -> Detection {
        detect_by_tags_or_model_type(
            config_json,
            INKLING_ARCH_TAGS,
            INKLING_MODEL_TYPES,
            "Missing Inkling2Loop architecture tag or inkling2_loop model_type",
        )
    }

    fn spec(&self, config_json: &Value) -> Result<ModelSpec, ArchError> {
        InklingLoopConfig::from_config_json(config_json)?.to_model_spec(config_json)
    }

    fn namer(&self) -> &dyn TensorNamer {
        &INKLING_NAMER
    }

    fn gguf_arch(&self) -> &'static str {
        GGUF_ARCH_INKLING2_LOOP
    }
}

/// Architecture adapter for `sensenova/SenseNova-Loop-9B` (`sensenova_loop`).
#[derive(Debug, Clone, Copy, Default)]
pub struct SenseNovaLoopArch;

impl Architecture for SenseNovaLoopArch {
    fn id(&self) -> ArchId {
        ARCH_ID_SENSENOVA_LOOP
    }

    fn detect(&self, config_json: &Value) -> Detection {
        detect_by_tags_or_model_type(
            config_json,
            SENSENOVA_ARCH_TAGS,
            SENSENOVA_MODEL_TYPES,
            "Missing SenseNovaLoop architecture tag or sensenova_loop model_type",
        )
    }

    fn spec(&self, config_json: &Value) -> Result<ModelSpec, ArchError> {
        SenseNovaLoopConfig::from_config_json(config_json)?.to_model_spec(config_json)
    }

    fn namer(&self) -> &dyn TensorNamer {
        &SENSENOVA_LOOP_NAMER
    }

    fn gguf_arch(&self) -> &'static str {
        GGUF_ARCH_SENSENOVA_LOOP
    }
}

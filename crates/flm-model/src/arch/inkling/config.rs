//! [`LoopSchedule`], [`AttnResConfig`], and [`InklingLoopConfig`] (`config.json` & `GGUF`
//! metadata parsing + `ModelSpec` construction) (`Track L198.B`).

use std::collections::BTreeMap;

use flm_common::{
    ActKind, ArchId, ArchQuirks, AttentionKind, AttentionSpec, CfgIdx, Dims, ExpertCount,
    ExpertLayout, GqaRopeMode, GqaSpec, HeadCount, LayerIdx, LayerPlan, MlpKind, MlpSpec,
    ModelSpec, MoeSpec, NormKind, NormSpec, ResidencyPolicy, RopeScaling, RopeSpec, RopeStyle,
    RoutingSpec, SharedExpertSpec, SigmoidGroupTopKSpec, StreamOptions, WindowSize,
};
use flm_safetensors::GgufMetadataValue;
use serde_json::{Map, Value};

pub use super::{
    constants::*,
    sensenova::{MhcConfig, SenseNovaLayerKind, SenseNovaLoopConfig},
};
use super::{
    constants::{
        ALLOWED_INKLING_LOOP_KEYS, ALLOWED_INKLING_MTP_KEYS, ALLOWED_INKLING_TEXT_KEYS,
        ALLOWED_INKLING_TOP_KEYS, ALLOWED_INKLING_VISION_KEYS, ALLOWED_QUANT_KEYS,
        ATTN_CFG_GLOBAL_NOPE, ATTN_CFG_LOCAL_SWA, ATTN_CFG_ONLY_GLOBAL,
        DEFAULT_INKLING_GGUF_HEAD_COUNT, DEFAULT_INKLING_GGUF_HEAD_COUNT_KV,
        DEFAULT_INKLING_GGUF_HEAD_DIM, FLAT_SIGMOID_N_GROUP, FLAT_SIGMOID_TOPK_GROUP,
        MLP_CFG_PRIMARY, UNIT_F64, ZERO_USIZE,
    },
    parse::{
        gguf_optional_bool, gguf_optional_non_negative_f32, gguf_optional_positive_f32,
        gguf_optional_positive_f32_opt, gguf_optional_positive_f64,
        gguf_optional_positive_usize_opt, gguf_optional_usize, gguf_required_positive_usize,
        gguf_required_usize, optional_bool_strict, optional_bool_with_fallback,
        optional_non_negative_f32_strict, optional_positive_f32_default, optional_positive_f32_opt,
        optional_positive_f64_strict, optional_positive_usize_strict, optional_usize_strict,
        parse_head_triple, parse_inkling_max_pos, parse_local_layer_ids, reject_unknown_keys,
        require_positive_usize_strict, require_positive_usize_with_fallback, require_usize_strict,
        resolve_gguf_vocab_size, validate_optional_subobject,
    },
};
use crate::arch::{
    helpers::extract_quant_scheme,
    registry::{ArchError, ERR_EXPECTED_JSON_OBJECT},
};

/// Segment of the unrolled execution graph that owns a logical layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LoopRegion {
    /// Non-looped prelude layer (`0..core_start`).
    Prelude {
        /// Physical weight layer index.
        physical_layer: usize,
    },
    /// Recurrent core layer (`core_start..core_end`) executed on pass `pass`.
    Core {
        /// Physical weight layer index.
        physical_layer: usize,
        /// Zero-based loop pass index (`0..num_passes`).
        pass: usize,
    },
    /// Non-looped coda layer (`core_end..num_physical_layers`).
    Coda {
        /// Physical weight layer index.
        physical_layer: usize,
    },
}

/// Complete mapping between one logical KV/execution layer and its physical weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LogicalLayerMapping {
    /// Zero-based logical layer index (`0..logical_layer_count`).
    pub logical_layer: usize,
    /// Zero-based physical weight layer index (`0..num_physical_layers`).
    pub physical_layer: usize,
    /// Loop pass index (`Some(0..num_passes)` for core layers, `None` for prelude/coda).
    pub pass: Option<usize>,
    /// Execution region discriminator.
    pub region: LoopRegion,
}

/// Validated multi-pass loop unrolling schedule (`prelude + (core_end - core_start) * num_passes + coda`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LoopSchedule {
    /// Total physical transformer weight layers stored in the checkpoint.
    pub num_physical_layers: usize,
    /// Number of leading non-looped prelude layers (`== core_start`).
    pub prelude_layers: usize,
    /// Inclusive starting physical layer index of the looped core.
    pub core_start: usize,
    /// Exclusive ending physical layer index of the looped core.
    pub core_end: usize,
    /// Number of times `core_start..core_end` executes per token.
    pub num_passes: usize,
    /// Number of trailing non-looped coda layers (`== num_physical_layers - core_end`).
    pub coda_layers: usize,
    /// Bottleneck rank of the gated inter-pass recurrence (`gate_rank`).
    pub gate_rank: usize,
    logical_layers: usize,
}

impl LoopSchedule {
    /// Constructs and validates a [`LoopSchedule`] with checked arithmetic.
    ///
    /// # Errors
    /// Returns [`ArchError::UnsupportedFeature`] for unsupported pass counts (`0` or `> 64`) or
    /// invalid `gate_rank`, and [`ArchError::ParseError`] for out-of-range layer bounds or overflow.
    pub fn new(
        num_physical_layers: usize,
        core_start: usize,
        core_end: usize,
        num_passes: usize,
        gate_rank: usize,
        arch: ArchId,
    ) -> Result<Self, ArchError> {
        if num_physical_layers == ZERO_USIZE {
            return Err(ArchError::ParseError {
                arch,
                err: format!("'{KEY_NUM_HIDDEN_LAYERS}' must be > 0"),
            });
        }
        if core_start >= core_end || core_end > num_physical_layers {
            return Err(ArchError::ParseError {
                arch,
                err: format!(
                    "invalid loop range {core_start}..{core_end} for {num_physical_layers} physical layers"
                ),
            });
        }
        if !(MIN_LOOP_PASSES..=MAX_LOOP_PASSES).contains(&num_passes) {
            return Err(ArchError::UnsupportedFeature {
                arch,
                feature: KEY_NUM_PASSES.to_owned(),
                value: num_passes.to_string(),
            });
        }
        if gate_rank < MIN_GATE_RANK {
            return Err(ArchError::UnsupportedFeature {
                arch,
                feature: KEY_GATE_RANK.to_owned(),
                value: gate_rank.to_string(),
            });
        }
        let prelude_layers = core_start;
        let core_len = core_end - core_start;
        let coda_layers = num_physical_layers - core_end;
        let looped_core =
            core_len
                .checked_mul(num_passes)
                .ok_or_else(|| ArchError::ParseError {
                    arch,
                    err: "logical looped core layer count overflow".to_owned(),
                })?;
        let logical_layers = prelude_layers
            .checked_add(looped_core)
            .and_then(|v| v.checked_add(coda_layers))
            .ok_or_else(|| ArchError::ParseError {
                arch,
                err: "total logical layer count overflow".to_owned(),
            })?;
        Ok(Self {
            num_physical_layers,
            prelude_layers,
            core_start,
            core_end,
            num_passes,
            coda_layers,
            gate_rank,
            logical_layers,
        })
    }

    /// Number of physical layers inside the recurrent core (`core_end - core_start`).
    #[must_use]
    pub const fn core_layer_count(&self) -> usize {
        self.core_end - self.core_start
    }

    /// Physical core layer index range (`core_start..core_end`).
    #[must_use]
    pub const fn core_range(&self) -> core::ops::Range<usize> {
        self.core_start..self.core_end
    }

    /// Total number of unrolled logical layers (`prelude + core * num_passes + coda`).
    #[must_use]
    pub const fn logical_layer_count(&self) -> usize {
        self.logical_layers
    }

    /// Resolves the logical layer index for a prelude physical layer (`0..core_start`).
    #[must_use]
    pub const fn logical_index_for_prelude(&self, physical_layer: usize) -> Option<usize> {
        if physical_layer < self.prelude_layers {
            Some(physical_layer)
        } else {
            None
        }
    }

    /// Resolves the logical layer index for `(physical_layer, pass)` inside the looped core.
    #[must_use]
    pub const fn logical_index_for_core(
        &self,
        physical_layer: usize,
        pass: usize,
    ) -> Option<usize> {
        if physical_layer < self.core_start
            || physical_layer >= self.core_end
            || pass >= self.num_passes
        {
            return None;
        }
        Some(
            self.prelude_layers
                + pass * self.core_layer_count()
                + (physical_layer - self.core_start),
        )
    }

    /// Resolves the logical layer index for a coda physical layer (`core_end..num_physical_layers`).
    #[must_use]
    pub const fn logical_index_for_coda(&self, physical_layer: usize) -> Option<usize> {
        if physical_layer < self.core_end || physical_layer >= self.num_physical_layers {
            return None;
        }
        Some(
            self.prelude_layers
                + self.num_passes * self.core_layer_count()
                + (physical_layer - self.core_end),
        )
    }

    /// Maps a logical layer index (`0..logical_layer_count()`) back to its physical weight layer
    /// and pass index.
    #[must_use]
    pub const fn map_logical_layer(&self, logical_layer: usize) -> Option<LogicalLayerMapping> {
        if logical_layer >= self.logical_layers {
            return None;
        }
        if logical_layer < self.prelude_layers {
            return Some(LogicalLayerMapping {
                logical_layer,
                physical_layer: logical_layer,
                pass: None,
                region: LoopRegion::Prelude {
                    physical_layer: logical_layer,
                },
            });
        }
        let core_total = self.num_passes * self.core_layer_count();
        let after_prelude = logical_layer - self.prelude_layers;
        if after_prelude < core_total {
            let core_len = self.core_layer_count();
            let pass = after_prelude.div_euclid(core_len);
            let offset = after_prelude.rem_euclid(core_len);
            let physical_layer = self.core_start + offset;
            return Some(LogicalLayerMapping {
                logical_layer,
                physical_layer,
                pass: Some(pass),
                region: LoopRegion::Core {
                    physical_layer,
                    pass,
                },
            });
        }
        let physical_layer = self.core_end + (after_prelude - core_total);
        Some(LogicalLayerMapping {
            logical_layer,
            physical_layer,
            pass: None,
            region: LoopRegion::Coda { physical_layer },
        })
    }

    /// Materializes every [`LogicalLayerMapping`] in execution order (`0..logical_layer_count()`).
    #[must_use]
    pub fn all_logical_mappings(&self) -> Vec<LogicalLayerMapping> {
        let mut out = Vec::with_capacity(self.logical_layers);
        for idx in ZERO_USIZE..self.logical_layers {
            if let Some(mapping) = self.map_logical_layer(idx) {
                out.push(mapping);
            }
        }
        out
    }
}

/// Depth-wise inter-block residual attention (`AttnRes`) configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AttnResConfig {
    /// Whether `AttnRes` depth aggregation is active.
    pub enabled: bool,
    /// Number of layers aggregated per committed residual block (`n_layers_per_attn_res_block`).
    pub layers_per_block: usize,
    /// Whether candidate block values are RMS-normalized prior to weighted summation.
    pub normalize_values: bool,
}

/// Validated `thinkingmachines/Inkling-2-Mini` (`inkling2_loop`) configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct InklingLoopConfig {
    /// Model hidden dimension (`hidden_size`).
    pub hidden_size: usize,
    /// Number of distinct physical layers stored in weights (`num_hidden_layers`).
    pub num_physical_layers: usize,
    /// Padded vocabulary size (`vocab_size`).
    pub vocab_size: usize,
    /// Optional unpadded tokenizer vocabulary size (`unpadded_vocab_size`).
    pub unpadded_vocab_size: Option<usize>,
    /// Maximum context length (`model_max_length` or `max_position_embeddings`).
    pub max_position_embeddings: usize,
    /// Whether embedding and unembedding weights are tied.
    pub tie_word_embeddings: bool,
    /// Global attention query head count.
    pub num_attention_heads: usize,
    /// Global attention KV head count.
    pub num_key_value_heads: usize,
    /// Global attention per-head dimension.
    pub head_dim: usize,
    /// Local sliding-window query head count.
    pub swa_num_attention_heads: usize,
    /// Local sliding-window KV head count.
    pub swa_num_key_value_heads: usize,
    /// Local sliding-window per-head dimension.
    pub swa_head_dim: usize,
    /// Local sliding window span in tokens (`None` when all layers are global `NoPE`).
    pub sliding_window_size: Option<usize>,
    /// Sorted unique physical indices using local sliding-window attention.
    pub local_layer_ids: Vec<usize>,
    /// Dynamic relative position projection width (`d_rel`).
    pub d_rel: usize,
    /// Maximum clamped relative causal distance (`rel_extent`).
    pub rel_extent: usize,
    /// Whether query projections carry additive bias.
    pub q_bias: bool,
    /// Whether output projections carry additive bias.
    pub o_bias: bool,
    /// Position threshold below which `log(pos)` temperature scaling stays `1.0`.
    pub log_scaling_n_floor: usize,
    /// Uncapped logarithmic temperature scaling coefficient (`alpha`).
    pub log_scaling_alpha: f32,
    /// `RMSNorm` epsilon.
    pub rms_norm_eps: f64,
    /// Whether value heads apply parameter-free `RMSNorm`.
    pub use_value_norm_no_gamma: bool,
    /// Optional per-head L2 clipping threshold for queries/keys.
    pub qk_l2_clip_threshold: Option<f32>,
    /// Optional per-head L2 clipping threshold for relative position query vectors.
    pub rel_l2_clip_threshold: Option<f32>,
    /// Optional final LM-head logit softcapping bound.
    pub final_logit_softcapping: Option<f32>,
    /// Causal depthwise short convolution kernel width (`sconv_kernel_size`).
    pub sconv_kernel_size: usize,
    /// Depth-wise inter-block residual attention configuration.
    pub attn_res: AttnResConfig,
    /// Total routed experts per `MoE` layer.
    pub n_routed_experts: usize,
    /// Active routed experts selected per token.
    pub num_experts_per_tok: usize,
    /// Number of shared experts per `MoE` layer.
    pub n_shared_experts: usize,
    /// Per-expert `SwiGLU` intermediate width.
    pub intermediate_size: usize,
    /// Softcap applied to the `SwiGLU` gate projection (`activation.situ_beta`).
    pub mlp_gate_softcap: Option<f32>,
    /// Softcap applied to the `SwiGLU` up projection (`activation.situ_linear_beta`).
    pub mlp_up_softcap: Option<f32>,
    /// Routing weight multiplier (`route_scale`).
    pub route_scale: f32,
    /// Whether the `MoE` router uses additive expert selection bias.
    pub use_gate_bias: bool,
    /// Multi-pass recurrent loop unrolling schedule.
    pub schedule: LoopSchedule,
}

struct InklingAttentionDims {
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    swa_num_attention_heads: usize,
    swa_num_key_value_heads: usize,
    swa_head_dim: usize,
    sliding_window_size: Option<usize>,
    local_layer_ids: Vec<usize>,
}

impl InklingLoopConfig {
    /// Total number of unrolled logical layers (`schedule.logical_layer_count()`).
    #[must_use]
    pub const fn logical_layer_count(&self) -> usize {
        self.schedule.logical_layer_count()
    }

    /// Returns `true` if `physical_layer` uses local sliding-window attention.
    #[must_use]
    pub fn is_physical_layer_local(&self, physical_layer: usize) -> bool {
        self.local_layer_ids.binary_search(&physical_layer).is_ok()
    }

    /// Returns `true` if `logical_layer` maps to a local sliding-window attention layer.
    ///
    /// # Errors
    /// Returns [`ArchError::ParseError`] if `logical_layer >= logical_layer_count()`.
    pub fn is_logical_layer_local(&self, logical_layer: usize) -> Result<bool, ArchError> {
        let mapping = self
            .schedule
            .map_logical_layer(logical_layer)
            .ok_or_else(|| ArchError::ParseError {
                arch: ARCH_ID_INKLING2_LOOP,
                err: format!(
                    "logical layer {logical_layer} out of bounds (len={})",
                    self.logical_layer_count()
                ),
            })?;
        Ok(self.is_physical_layer_local(mapping.physical_layer))
    }

    /// Strictly parses and validates an `Inkling-2-Mini` `config.json`.
    ///
    /// # Errors
    /// Returns [`ArchError::UnsupportedFeature`] for unknown keys, `is_varloop = true`, or
    /// unsupported pass counts, and [`ArchError::ParseError`] for missing or invalid fields.
    pub fn from_config_json(config_json: &Value) -> Result<Self, ArchError> {
        let arch = ARCH_ID_INKLING2_LOOP;
        let (top, text) = unwrap_and_validate_inkling_sections(config_json, arch)?;
        let hidden_size = require_positive_usize_strict(text, KEY_HIDDEN_SIZE, arch)?;
        let num_physical_layers = require_positive_usize_strict(text, KEY_NUM_HIDDEN_LAYERS, arch)?;
        let vocab_size = require_positive_usize_with_fallback(text, top, KEY_VOCAB_SIZE, arch)?;
        let unpadded_vocab_size =
            optional_positive_usize_strict(text, KEY_UNPADDED_VOCAB_SIZE, arch)?;
        if let Some(unpadded) = unpadded_vocab_size
            && unpadded > vocab_size
        {
            return Err(ArchError::ParseError {
                arch,
                err: format!(
                    "'{KEY_UNPADDED_VOCAB_SIZE}' ({unpadded}) exceeds '{KEY_VOCAB_SIZE}' ({vocab_size})"
                ),
            });
        }
        let attn = parse_inkling_attention_dims(text, hidden_size, num_physical_layers, arch)?;
        let n_routed_experts = require_positive_usize_strict(text, KEY_N_ROUTED_EXPERTS, arch)?;
        let num_experts_per_tok =
            require_positive_usize_strict(text, KEY_NUM_EXPERTS_PER_TOK, arch)?;
        if num_experts_per_tok > n_routed_experts {
            return Err(ArchError::ParseError {
                arch,
                err: format!(
                    "'{KEY_NUM_EXPERTS_PER_TOK}' ({num_experts_per_tok}) exceeds '{KEY_N_ROUTED_EXPERTS}' ({n_routed_experts})"
                ),
            });
        }
        let log_scaling_n_floor =
            match optional_positive_usize_strict(text, KEY_LOG_SCALING_N_FLOOR, arch)? {
                Some(v) => v,
                None => DEFAULT_LOG_SCALING_N_FLOOR,
            };
        let sconv_kernel_size =
            match optional_positive_usize_strict(text, KEY_SCONV_KERNEL_SIZE, arch)? {
                Some(v) => v,
                None => DEFAULT_SCONV_KERNEL_SIZE,
            };
        Ok(Self {
            hidden_size,
            num_physical_layers,
            vocab_size,
            unpadded_vocab_size,
            max_position_embeddings: parse_inkling_max_pos(text, top, arch)?,
            tie_word_embeddings: optional_bool_with_fallback(
                text,
                top,
                KEY_TIE_WORD_EMBEDDINGS,
                false,
                arch,
            )?,
            num_attention_heads: attn.num_attention_heads,
            num_key_value_heads: attn.num_key_value_heads,
            head_dim: attn.head_dim,
            swa_num_attention_heads: attn.swa_num_attention_heads,
            swa_num_key_value_heads: attn.swa_num_key_value_heads,
            swa_head_dim: attn.swa_head_dim,
            sliding_window_size: attn.sliding_window_size,
            local_layer_ids: attn.local_layer_ids,
            d_rel: require_positive_usize_strict(text, KEY_D_REL, arch)?,
            rel_extent: require_positive_usize_strict(text, KEY_REL_EXTENT, arch)?,
            q_bias: optional_bool_strict(text, KEY_Q_BIAS, false, arch)?,
            o_bias: optional_bool_strict(text, KEY_O_BIAS, false, arch)?,
            log_scaling_n_floor,
            log_scaling_alpha: optional_non_negative_f32_strict(
                text,
                KEY_LOG_SCALING_ALPHA,
                DEFAULT_LOG_SCALING_ALPHA,
                arch,
            )?,
            rms_norm_eps: optional_positive_f64_strict(
                text,
                KEY_RMS_NORM_EPS,
                DEFAULT_LOOP_RMS_NORM_EPS,
                arch,
            )?,
            use_value_norm_no_gamma: optional_bool_strict(
                text,
                KEY_USE_VALUE_NORM_NO_GAMMA,
                false,
                arch,
            )?,
            qk_l2_clip_threshold: optional_positive_f32_opt(text, KEY_QK_L2_CLIP_THRESHOLD, arch)?,
            rel_l2_clip_threshold: optional_positive_f32_opt(
                text,
                KEY_REL_L2_CLIP_THRESHOLD,
                arch,
            )?,
            final_logit_softcapping: optional_positive_f32_opt(
                text,
                KEY_FINAL_LOGIT_SOFTCAPPING,
                arch,
            )?,
            sconv_kernel_size,
            attn_res: parse_attn_res_config(text, num_physical_layers, arch)?,
            n_routed_experts,
            num_experts_per_tok,
            n_shared_experts: optional_usize_strict(text, KEY_N_SHARED_EXPERTS, ZERO_USIZE, arch)?,
            intermediate_size: require_positive_usize_strict(text, KEY_INTERMEDIATE_SIZE, arch)?,
            mlp_gate_softcap: optional_positive_f32_opt(text, KEY_MLP_GATE_SOFTCAP, arch)?,
            mlp_up_softcap: optional_positive_f32_opt(text, KEY_MLP_UP_SOFTCAP, arch)?,
            route_scale: optional_positive_f32_default(
                text,
                KEY_ROUTE_SCALE,
                DEFAULT_INKLING_ROUTE_SCALE,
                arch,
            )?,
            use_gate_bias: optional_bool_strict(text, KEY_USE_GATE_BIAS, true, arch)?,
            schedule: parse_inkling_loop_schedule(text, num_physical_layers, arch)?,
        })
    }

    /// Parses and validates an `Inkling-2-Mini` configuration from `GGUF` metadata KV pairs.
    ///
    /// # Errors
    /// Returns [`ArchError`] on architecture mismatch, missing keys, `loop.varying = true`, or
    /// non-zero `rope.dimension_count`.
    pub fn from_gguf_metadata(
        metadata: &BTreeMap<String, GgufMetadataValue>,
    ) -> Result<Self, ArchError> {
        let arch = ARCH_ID_INKLING2_LOOP;
        validate_inkling_gguf_header(metadata, arch)?;
        let num_physical_layers =
            gguf_required_positive_usize(metadata, GGUF_KEY_BLOCK_COUNT, arch)?;
        let (num_attention_heads, num_key_value_heads, head_dim) =
            parse_inkling_gguf_heads(metadata, arch)?;
        let intermediate_size = match gguf_optional_positive_usize_opt(
            metadata,
            GGUF_KEY_EXPERT_FEED_FORWARD_LENGTH,
            arch,
        )? {
            Some(v) => v,
            None => gguf_required_positive_usize(metadata, GGUF_KEY_FEED_FORWARD_LENGTH, arch)?,
        };
        let n_routed_experts = gguf_required_positive_usize(metadata, GGUF_KEY_EXPERT_COUNT, arch)?;
        let num_experts_per_tok =
            gguf_required_positive_usize(metadata, GGUF_KEY_EXPERT_USED_COUNT, arch)?;
        if num_experts_per_tok > n_routed_experts {
            return Err(ArchError::ParseError {
                arch,
                err: format!(
                    "'{GGUF_KEY_EXPERT_USED_COUNT}' ({num_experts_per_tok}) exceeds '{GGUF_KEY_EXPERT_COUNT}' ({n_routed_experts})"
                ),
            });
        }
        let schedule = LoopSchedule::new(
            num_physical_layers,
            gguf_required_usize(metadata, GGUF_KEY_LOOP_START, arch)?,
            gguf_required_positive_usize(metadata, GGUF_KEY_LOOP_END, arch)?,
            gguf_required_usize(metadata, GGUF_KEY_LOOP_COUNT, arch)?,
            gguf_required_usize(metadata, GGUF_KEY_LOOP_GATE_RANK, arch)?,
            arch,
        )?;
        let sliding_window_size =
            gguf_optional_positive_usize_opt(metadata, GGUF_KEY_SLIDING_WINDOW, arch)?;
        let block_size =
            match gguf_optional_positive_usize_opt(metadata, GGUF_KEY_ATTN_RES_BLOCK_SIZE, arch)? {
                Some(v) => v,
                None => num_physical_layers,
            };
        let local_layer_ids = if sliding_window_size.is_some() {
            (ZERO_USIZE..num_physical_layers)
                .filter(|&layer_idx| !(layer_idx + 1).is_multiple_of(block_size))
                .collect()
        } else {
            Vec::new()
        };
        let sconv_kernel_size =
            match gguf_optional_positive_usize_opt(metadata, GGUF_KEY_SHORTCONV_L_CACHE, arch)? {
                Some(v) => v,
                None => DEFAULT_SCONV_KERNEL_SIZE,
            };
        let log_scaling_n_floor =
            match gguf_optional_positive_usize_opt(metadata, GGUF_KEY_LOG_SCALE_FLOOR, arch)? {
                Some(v) => v,
                None => DEFAULT_LOG_SCALING_N_FLOOR,
            };
        Ok(Self {
            hidden_size: gguf_required_positive_usize(metadata, GGUF_KEY_EMBEDDING_LENGTH, arch)?,
            num_physical_layers,
            vocab_size: resolve_gguf_vocab_size(metadata, arch)?,
            unpadded_vocab_size: None,
            max_position_embeddings: gguf_required_positive_usize(
                metadata,
                GGUF_KEY_CONTEXT_LENGTH,
                arch,
            )?,
            tie_word_embeddings: false,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            swa_num_attention_heads: num_attention_heads,
            swa_num_key_value_heads: num_key_value_heads,
            swa_head_dim: head_dim,
            sliding_window_size,
            local_layer_ids,
            d_rel: gguf_required_positive_usize(metadata, GGUF_KEY_RELATIVE_LENGTH, arch)?,
            rel_extent: gguf_required_positive_usize(metadata, GGUF_KEY_RELATIVE_EXTENT, arch)?,
            q_bias: false,
            o_bias: false,
            log_scaling_n_floor,
            log_scaling_alpha: gguf_optional_non_negative_f32(
                metadata,
                GGUF_KEY_LOG_SCALE_ALPHA,
                DEFAULT_LOG_SCALING_ALPHA,
                arch,
            )?,
            rms_norm_eps: gguf_optional_positive_f64(
                metadata,
                GGUF_KEY_RMS_EPSILON,
                DEFAULT_LOOP_RMS_NORM_EPS,
                arch,
            )?,
            use_value_norm_no_gamma: true,
            qk_l2_clip_threshold: gguf_optional_positive_f32_opt(metadata, GGUF_KEY_QK_CLIP, arch)?,
            rel_l2_clip_threshold: gguf_optional_positive_f32_opt(
                metadata,
                GGUF_KEY_RELATIVE_CLIP,
                arch,
            )?,
            final_logit_softcapping: gguf_optional_positive_f32_opt(
                metadata,
                GGUF_KEY_FINAL_LOGIT_SOFTCAPPING,
                arch,
            )?,
            sconv_kernel_size,
            attn_res: AttnResConfig {
                enabled: true,
                layers_per_block: block_size,
                normalize_values: true,
            },
            n_routed_experts,
            num_experts_per_tok,
            n_shared_experts: ZERO_USIZE,
            intermediate_size,
            mlp_gate_softcap: gguf_optional_positive_f32_opt(metadata, GGUF_KEY_SITU_BETA, arch)?,
            mlp_up_softcap: gguf_optional_positive_f32_opt(
                metadata,
                GGUF_KEY_SITU_LINEAR_BETA,
                arch,
            )?,
            route_scale: gguf_optional_positive_f32(
                metadata,
                GGUF_KEY_EXPERT_WEIGHTS_SCALE,
                DEFAULT_INKLING_ROUTE_SCALE,
                arch,
            )?,
            use_gate_bias: true,
            schedule,
        })
    }

    /// Converts this validated [`InklingLoopConfig`] into an unrolled canonical [`ModelSpec`] with
    /// `logical_layer_count()` non-recurrent `NoPE` layers, natively eligible for `FLMIKV1` KV
    /// cartridges via [`crate::modules::sparse_kv::check_cartridge_eligibility`].
    ///
    /// # Errors
    /// Returns [`ArchError::ParseError`] if layer mapping fails.
    pub fn to_model_spec(&self, config_json: &Value) -> Result<ModelSpec, ArchError> {
        let global_gqa = AttentionSpec::Gqa(GqaSpec {
            q_heads: HeadCount::new(self.num_attention_heads),
            kv_heads: HeadCount::new(self.num_key_value_heads),
            head_dim: self.head_dim,
            qkv_bias: self.q_bias,
            qk_norm: None,
            sliding_window: None,
            logit_softcap: None,
            attn_output_gate: true,
            rope_mode: GqaRopeMode::NoPositionalEncoding,
        });
        let (attn_cfgs, has_local) = if let Some(win) = self.sliding_window_size
            && !self.local_layer_ids.is_empty()
        {
            let local_gqa = AttentionSpec::Gqa(GqaSpec {
                q_heads: HeadCount::new(self.swa_num_attention_heads),
                kv_heads: HeadCount::new(self.swa_num_key_value_heads),
                head_dim: self.swa_head_dim,
                qkv_bias: self.q_bias,
                qk_norm: None,
                sliding_window: Some(WindowSize::new(win)),
                logit_softcap: None,
                attn_output_gate: true,
                rope_mode: GqaRopeMode::NoPositionalEncoding,
            });
            (vec![local_gqa, global_gqa], true)
        } else {
            (vec![global_gqa], false)
        };
        let shared = (self.n_shared_experts > ZERO_USIZE).then_some(SharedExpertSpec {
            intermediate: self.intermediate_size * self.n_shared_experts,
            gated: false,
        });
        let moe_spec = MlpSpec::Moe(MoeSpec {
            n_routed: ExpertCount::new(self.n_routed_experts),
            top_k: ExpertCount::new(self.num_experts_per_tok),
            shared,
            intermediate: self.intermediate_size,
            act: ActKind::Swiglu,
            routing: RoutingSpec::SigmoidGroupTopK(Box::new(SigmoidGroupTopKSpec {
                n_group: FLAT_SIGMOID_N_GROUP,
                topk_group: FLAT_SIGMOID_TOPK_GROUP,
                expert_bias: self.use_gate_bias,
                scaling: self.route_scale,
                norm_topk: true,
            })),
            layout: ExpertLayout::Stacked,
        });
        let logical_count = self.logical_layer_count();
        let mut layers = Vec::with_capacity(logical_count);
        for logical_idx in ZERO_USIZE..logical_count {
            let is_local = self.is_logical_layer_local(logical_idx)?;
            let attn_cfg = if has_local {
                CfgIdx::new(if is_local {
                    ATTN_CFG_LOCAL_SWA
                } else {
                    ATTN_CFG_GLOBAL_NOPE
                })
            } else {
                CfgIdx::new(ATTN_CFG_ONLY_GLOBAL)
            };
            layers.push(LayerPlan::new(
                LayerIdx::new(logical_idx),
                AttentionKind::Gqa,
                attn_cfg,
                MlpKind::Moe,
                CfgIdx::new(MLP_CFG_PRIMARY),
            ));
        }
        Ok(ModelSpec {
            arch: ARCH_ID_INKLING2_LOOP,
            dims: Dims {
                hidden_size: self.hidden_size,
                vocab_size: self.vocab_size,
                num_hidden_layers: logical_count,
                max_position_embeddings: self.max_position_embeddings,
                tie_word_embeddings: self.tie_word_embeddings,
            },
            layers,
            attn_cfgs,
            mlp_cfgs: vec![moe_spec],
            rope: RopeSpec {
                theta: DEFAULT_NOPE_PLACEHOLDER_ROPE_THETA,
                style: RopeStyle::Neox,
                partial_rotary_factor: UNIT_F64,
                scaling: RopeScaling::None,
            },
            norm: NormSpec {
                eps: self.rms_norm_eps,
                kind: NormKind::RmsNorm,
            },
            quant: extract_quant_scheme(config_json),
            residency: ResidencyPolicy::StreamedExperts(StreamOptions::baseline()),
            quirks: ArchQuirks::for_arch(ARCH_ID_INKLING2_LOOP),
        })
    }
}

type ConfigSections<'a> = (&'a Map<String, Value>, &'a Map<String, Value>);

fn unwrap_and_validate_inkling_sections(
    config_json: &Value,
    arch: ArchId,
) -> Result<ConfigSections<'_>, ArchError> {
    let top = config_json
        .as_object()
        .ok_or_else(|| ArchError::ParseError {
            arch,
            err: ERR_EXPECTED_JSON_OBJECT.to_owned(),
        })?;
    let text = match top.get(KEY_TEXT_CONFIG) {
        Some(Value::Object(nested)) => {
            reject_unknown_keys(top, ALLOWED_INKLING_TOP_KEYS, arch)?;
            reject_unknown_keys(nested, ALLOWED_INKLING_TEXT_KEYS, arch)?;
            nested
        }
        Some(other) => {
            return Err(ArchError::UnsupportedFeature {
                arch,
                feature: KEY_TEXT_CONFIG.to_owned(),
                value: other.to_string(),
            });
        }
        None => {
            reject_unknown_keys(top, ALLOWED_INKLING_TEXT_KEYS, arch)?;
            top
        }
    };
    validate_optional_subobject(top, KEY_VISION_CONFIG, ALLOWED_INKLING_VISION_KEYS, arch)?;
    validate_optional_subobject(top, KEY_MTP_CONFIG, ALLOWED_INKLING_MTP_KEYS, arch)?;
    validate_optional_subobject(top, KEY_QUANTIZATION_CONFIG, ALLOWED_QUANT_KEYS, arch)?;
    validate_optional_subobject(top, KEY_QUANTIZATION, ALLOWED_QUANT_KEYS, arch)?;
    validate_optional_subobject(text, KEY_QUANTIZATION_CONFIG, ALLOWED_QUANT_KEYS, arch)?;
    validate_optional_subobject(text, KEY_QUANTIZATION, ALLOWED_QUANT_KEYS, arch)?;
    Ok((top, text))
}

fn parse_inkling_attention_dims(
    text: &Map<String, Value>,
    hidden_size: usize,
    num_physical_layers: usize,
    arch: ArchId,
) -> Result<InklingAttentionDims, ArchError> {
    let (num_attention_heads, num_key_value_heads, head_dim) = parse_head_triple(
        text,
        KEY_NUM_ATTENTION_HEADS,
        KEY_NUM_KEY_VALUE_HEADS,
        KEY_HEAD_DIM,
        hidden_size,
        arch,
    )?;
    let swa_num_attention_heads =
        match optional_positive_usize_strict(text, KEY_SWA_NUM_ATTENTION_HEADS, arch)? {
            Some(v) => v,
            None => num_attention_heads,
        };
    let swa_num_key_value_heads =
        match optional_positive_usize_strict(text, KEY_SWA_NUM_KEY_VALUE_HEADS, arch)? {
            Some(v) => v,
            None => num_key_value_heads,
        };
    if !swa_num_attention_heads.is_multiple_of(swa_num_key_value_heads) {
        return Err(ArchError::ParseError {
            arch,
            err: format!(
                "'{KEY_SWA_NUM_ATTENTION_HEADS}' ({swa_num_attention_heads}) not divisible by '{KEY_SWA_NUM_KEY_VALUE_HEADS}' ({swa_num_key_value_heads})"
            ),
        });
    }
    let swa_head_dim = match optional_positive_usize_strict(text, KEY_SWA_HEAD_DIM, arch)? {
        Some(v) => v,
        None => head_dim,
    };
    let sliding_window_size = optional_positive_usize_strict(text, KEY_SLIDING_WINDOW_SIZE, arch)?;
    let local_layer_ids = parse_local_layer_ids(text, num_physical_layers, arch)?;
    if !local_layer_ids.is_empty() && sliding_window_size.is_none() {
        return Err(ArchError::ParseError {
            arch,
            err: format!("'{KEY_LOCAL_LAYER_IDS}' requires positive '{KEY_SLIDING_WINDOW_SIZE}'"),
        });
    }
    if local_layer_ids.len() >= num_physical_layers {
        return Err(ArchError::ParseError {
            arch,
            err: "Inkling config must contain at least one global NoPE physical layer".to_owned(),
        });
    }
    Ok(InklingAttentionDims {
        num_attention_heads,
        num_key_value_heads,
        head_dim,
        swa_num_attention_heads,
        swa_num_key_value_heads,
        swa_head_dim,
        sliding_window_size,
        local_layer_ids,
    })
}

fn parse_attn_res_config(
    text: &Map<String, Value>,
    num_physical_layers: usize,
    arch: ArchId,
) -> Result<AttnResConfig, ArchError> {
    let explicit_flag = match text.get(KEY_ATTN_RES) {
        None | Some(Value::Null) => None,
        Some(Value::Bool(flag)) => Some(*flag),
        Some(other) => {
            return Err(ArchError::ParseError {
                arch,
                err: format!("'{KEY_ATTN_RES}' must be a boolean, got {other}"),
            });
        }
    };
    let explicit_block =
        optional_positive_usize_strict(text, KEY_N_LAYERS_PER_ATTN_RES_BLOCK, arch)?;
    let normalize_values = optional_bool_strict(text, KEY_ATTN_RES_NORMALIZE_VALUES, true, arch)?;
    Ok(AttnResConfig {
        enabled: match explicit_flag {
            Some(flag) => flag,
            None => explicit_block.is_some(),
        },
        layers_per_block: match explicit_block {
            Some(block) => block,
            None => num_physical_layers,
        },
        normalize_values,
    })
}

fn parse_inkling_loop_schedule(
    text: &Map<String, Value>,
    num_physical_layers: usize,
    arch: ArchId,
) -> Result<LoopSchedule, ArchError> {
    let loop_obj = match text.get(KEY_LOOP_CONFIG) {
        Some(Value::Object(obj)) => {
            reject_unknown_keys(obj, ALLOWED_INKLING_LOOP_KEYS, arch)?;
            obj
        }
        Some(other) => {
            return Err(ArchError::UnsupportedFeature {
                arch,
                feature: KEY_LOOP_CONFIG.to_owned(),
                value: other.to_string(),
            });
        }
        None => {
            return Err(ArchError::ParseError {
                arch,
                err: format!("Missing required '{KEY_LOOP_CONFIG}'"),
            });
        }
    };
    if optional_bool_strict(loop_obj, KEY_IS_VARLOOP, false, arch)? {
        return Err(ArchError::UnsupportedFeature {
            arch,
            feature: KEY_IS_VARLOOP.to_owned(),
            value: true.to_string(),
        });
    }
    LoopSchedule::new(
        num_physical_layers,
        require_usize_strict(loop_obj, KEY_CORE_START, arch)?,
        require_positive_usize_strict(loop_obj, KEY_CORE_END, arch)?,
        require_usize_strict(loop_obj, KEY_NUM_PASSES, arch)?,
        require_usize_strict(loop_obj, KEY_GATE_RANK, arch)?,
        arch,
    )
}

fn validate_inkling_gguf_header(
    metadata: &BTreeMap<String, GgufMetadataValue>,
    arch: ArchId,
) -> Result<(), ArchError> {
    match metadata.get(GGUF_KEY_GENERAL_ARCHITECTURE) {
        Some(GgufMetadataValue::String(s)) if s.eq_ignore_ascii_case(GGUF_ARCH_INKLING2_LOOP) => {}
        Some(other) => {
            return Err(ArchError::UnsupportedFeature {
                arch,
                feature: GGUF_KEY_GENERAL_ARCHITECTURE.to_owned(),
                value: format!("{other:?}"),
            });
        }
        None => {
            return Err(ArchError::ParseError {
                arch,
                err: format!("Missing required '{GGUF_KEY_GENERAL_ARCHITECTURE}'"),
            });
        }
    }
    if let Some(rope_dim) = gguf_optional_usize(metadata, GGUF_KEY_ROPE_DIMENSION_COUNT, arch)?
        && rope_dim != ZERO_USIZE
    {
        return Err(ArchError::UnsupportedFeature {
            arch,
            feature: GGUF_KEY_ROPE_DIMENSION_COUNT.to_owned(),
            value: rope_dim.to_string(),
        });
    }
    if gguf_optional_bool(metadata, GGUF_KEY_LOOP_VARYING, false, arch)? {
        return Err(ArchError::UnsupportedFeature {
            arch,
            feature: GGUF_KEY_LOOP_VARYING.to_owned(),
            value: true.to_string(),
        });
    }
    Ok(())
}

fn parse_inkling_gguf_heads(
    metadata: &BTreeMap<String, GgufMetadataValue>,
    arch: ArchId,
) -> Result<(usize, usize, usize), ArchError> {
    let q_heads = match gguf_optional_positive_usize_opt(metadata, GGUF_KEY_HEAD_COUNT, arch)? {
        Some(v) => v,
        None => DEFAULT_INKLING_GGUF_HEAD_COUNT,
    };
    let kv_heads = match gguf_optional_positive_usize_opt(metadata, GGUF_KEY_HEAD_COUNT_KV, arch)? {
        Some(v) => v,
        None => DEFAULT_INKLING_GGUF_HEAD_COUNT_KV,
    };
    if !q_heads.is_multiple_of(kv_heads) {
        return Err(ArchError::ParseError {
            arch,
            err: format!(
                "'{GGUF_KEY_HEAD_COUNT}' ({q_heads}) not divisible by '{GGUF_KEY_HEAD_COUNT_KV}' ({kv_heads})"
            ),
        });
    }
    let head_dim = match gguf_optional_positive_usize_opt(metadata, GGUF_KEY_KEY_LENGTH, arch)? {
        Some(v) => v,
        None => DEFAULT_INKLING_GGUF_HEAD_DIM,
    };
    Ok((q_heads, kv_heads, head_dim))
}

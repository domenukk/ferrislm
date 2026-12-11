//! Strongly-typed Hugging Face safetensors and `GGUF` tensor namers for
//! `thinkingmachines/Inkling-2-Mini` (`INKLING_NAMER`) and `sensenova/SenseNova-Loop-9B`
//! (`SENSENOVA_LOOP_NAMER`) (`Track L198.B`).

use crate::arch::namer::{
    TensorName, TensorNamer, TensorRole, WeightPart, default_gguf_tensor_name,
};

// --- Inkling-2-Mini Hugging Face safetensors constants ---

/// HF tensor prefix for `Inkling-2-Mini` language model layers.
pub const HF_INKLING_LAYER_PREFIX: &str = "model.llm.layers";
/// HF tensor name for token embedding weight (`model.llm.embed.weight`).
pub const HF_INKLING_EMBED_WEIGHT: &str = "model.llm.embed.weight";
/// HF tensor name for post-embedding norm weight (`model.llm.embed_norm.weight`).
pub const HF_INKLING_EMBED_NORM_WEIGHT: &str = "model.llm.embed_norm.weight";
/// HF tensor name for final `RMSNorm` weight (`model.llm.norm.weight`).
pub const HF_INKLING_FINAL_NORM_WEIGHT: &str = "model.llm.norm.weight";
/// HF tensor name for unembedding (`lm_head`) weight (`model.llm.unembed.weight`).
pub const HF_INKLING_UNEMBED_WEIGHT: &str = "model.llm.unembed.weight";
/// HF tensor prefix for per-layer `AttnRes` attention queries.
pub const HF_INKLING_ATTN_RES_ATTN_PREFIX: &str = "model.llm.attn_res.attn_queries";
/// HF tensor prefix for per-layer `AttnRes` MLP queries.
pub const HF_INKLING_ATTN_RES_MLP_PREFIX: &str = "model.llm.attn_res.mlp_queries";
/// HF tensor name for final `AttnRes` output query.
pub const HF_INKLING_ATTN_RES_OUTPUT_QUERY: &str = "model.llm.attn_res.output_query";
/// HF tensor name for middle-cycle cross-pass hidden queries.
pub const HF_INKLING_CROSS_PASS_QUERIES: &str = "model.llm.middle_cycle_cross_pass_queries";
/// HF tensor name for middle-cycle cross-pass KV queries.
pub const HF_INKLING_CROSS_PASS_KV_QUERIES: &str = "model.llm.middle_cycle_cross_pass_kv_queries";
/// HF suffix for pre-attention norm.
pub const HF_INKLING_ATTN_NORM: &str = "attn_norm";
/// HF suffix for pre-MLP norm.
pub const HF_INKLING_MLP_NORM: &str = "mlp_norm";
/// HF suffix for global Q input norm.
pub const HF_INKLING_Q_INPUT_NORM: &str = "q_input_norm";
/// HF suffix for global K input norm.
pub const HF_INKLING_K_INPUT_NORM: &str = "k_input_norm";
/// HF suffix for global V input norm.
pub const HF_INKLING_V_INPUT_NORM: &str = "v_input_norm";
/// HF suffix for query projection (`attn.wq_du`).
pub const HF_INKLING_ATTN_Q: &str = "attn.wq_du";
/// HF suffix for key projection (`attn.wk_dv`).
pub const HF_INKLING_ATTN_K: &str = "attn.wk_dv";
/// HF suffix for value projection (`attn.wv_dv`).
pub const HF_INKLING_ATTN_V: &str = "attn.wv_dv";
/// HF suffix for output projection (`attn.wo_ud`).
pub const HF_INKLING_ATTN_O: &str = "attn.wo_ud";
/// HF suffix for relative-position query projection (`attn.wr_du`).
pub const HF_INKLING_ATTN_REL_Q: &str = "attn.wr_du";
/// HF suffix for relative-position logits projection (`attn.rel_logits_proj.proj`).
pub const HF_INKLING_ATTN_REL_LOGITS_PROJ: &str = "attn.rel_logits_proj.proj";
/// HF suffix for attention sink projection (`attn.attn_sink_proj`).
pub const HF_INKLING_ATTN_SINK_PROJ: &str = "attn.attn_sink_proj";
/// HF suffix for attention output gate (`attn.gate_attn`).
pub const HF_INKLING_ATTN_GATE: &str = "attn.gate_attn";
/// HF suffix for key short-conv weight (`attn.k_sconv.weight`).
pub const HF_INKLING_ATTN_K_SCONV_WEIGHT: &str = "attn.k_sconv.weight";
/// HF suffix for global key short-conv static weight (`attn.k_sconv.static_w`).
pub const HF_INKLING_ATTN_K_SCONV_STATIC: &str = "attn.k_sconv.static_w";
/// HF suffix for global key short-conv dynamic weight projection (`attn.k_sconv.weight_proj`).
pub const HF_INKLING_ATTN_K_SCONV_PROJ: &str = "attn.k_sconv.weight_proj";
/// HF suffix for value short-conv weight (`attn.v_sconv.weight`).
pub const HF_INKLING_ATTN_V_SCONV_WEIGHT: &str = "attn.v_sconv.weight";
/// HF suffix for global value short-conv static weight (`attn.v_sconv.static_w`).
pub const HF_INKLING_ATTN_V_SCONV_STATIC: &str = "attn.v_sconv.static_w";
/// HF suffix for global value short-conv dynamic weight projection (`attn.v_sconv.weight_proj`).
pub const HF_INKLING_ATTN_V_SCONV_PROJ: &str = "attn.v_sconv.weight_proj";
/// HF suffix for post-attention short-conv weight (`attn_sconv.weight`).
pub const HF_INKLING_ATTN_POST_SCONV: &str = "attn_sconv.weight";
/// HF suffix for post-MLP short-conv weight (`mlp_sconv.weight`).
pub const HF_INKLING_MLP_POST_SCONV: &str = "mlp_sconv.weight";
/// HF suffix for query L2 clip scale (`attn.q_l2_clip.scale`).
pub const HF_INKLING_ATTN_Q_CLIP: &str = "attn.q_l2_clip.scale";
/// HF suffix for relative-position L2 clip scale (`attn.rel_l2_clip.scale`).
pub const HF_INKLING_ATTN_REL_CLIP: &str = "attn.rel_l2_clip.scale";
/// HF segment for recurrent core controllers (`controllers`).
pub const HF_INKLING_CONTROLLERS: &str = "controllers";
/// HF controller weight suffix for down-projection (`down_weight`).
pub const HF_INKLING_CTRL_DOWN: &str = "down_weight";
/// HF controller weight suffix for forget gate (`forget_weight`).
pub const HF_INKLING_CTRL_FORGET: &str = "forget_weight";
/// HF controller weight suffix for gain gate (`gain_weight`).
pub const HF_INKLING_CTRL_GAIN: &str = "gain_weight";
/// HF controller target segment for attention (`attn`).
pub const HF_CTRL_TARGET_ATTN: &str = "attn";
/// HF controller target segment for keys (`k`).
pub const HF_CTRL_TARGET_K: &str = "k";
/// HF controller target segment for values (`v`).
pub const HF_CTRL_TARGET_V: &str = "v";
/// HF controller target segment for MLP (`mlp`).
pub const HF_CTRL_TARGET_MLP: &str = "mlp";
/// HF suffix for `MoE` router gate (`mlp.gate`).
pub const HF_INKLING_MLP_GATE: &str = "mlp.gate";
/// HF suffix for `MoE` router bias (`mlp.gate.bias`).
pub const HF_INKLING_MLP_GATE_BIAS: &str = "mlp.gate.bias";
/// HF suffix for stacked fused gate+up expert weight (`mlp.experts.w13_weight`).
pub const HF_INKLING_EXPERTS_W13_WEIGHT: &str = "mlp.experts.w13_weight";
/// HF suffix for stacked fused gate+up expert `NVFP4` scale (`mlp.experts.w13_weight_scale`).
pub const HF_INKLING_EXPERTS_W13_SCALE: &str = "mlp.experts.w13_weight_scale";
/// HF suffix for stacked fused gate+up expert `NVFP4` amax (`mlp.experts.w13_weight_amax`).
pub const HF_INKLING_EXPERTS_W13_AMAX: &str = "mlp.experts.w13_weight_amax";
/// HF suffix for stacked fused gate+up outer scale denominator.
pub const HF_INKLING_EXPERTS_W13_OUTER_DENOM: &str =
    "mlp.experts.w13_weight_outer_scale_denominator";
/// HF suffix for stacked down expert weight (`mlp.experts.w2_weight`).
pub const HF_INKLING_EXPERTS_W2_WEIGHT: &str = "mlp.experts.w2_weight";
/// HF suffix for stacked down expert `NVFP4` scale (`mlp.experts.w2_weight_scale`).
pub const HF_INKLING_EXPERTS_W2_SCALE: &str = "mlp.experts.w2_weight_scale";
/// HF suffix for stacked down expert `NVFP4` amax (`mlp.experts.w2_weight_amax`).
pub const HF_INKLING_EXPERTS_W2_AMAX: &str = "mlp.experts.w2_weight_amax";
/// HF suffix for stacked down outer scale denominator.
pub const HF_INKLING_EXPERTS_W2_OUTER_DENOM: &str = "mlp.experts.w2_weight_outer_scale_denominator";
/// HF vision patch embedding tensor name.
pub const HF_INKLING_VISION_PATCH_EMBED: &str =
    "model.visual.backbone.embeddings.patch_embedding.weight";
/// HF vision position embedding tensor name.
pub const HF_INKLING_VISION_POS_EMBED: &str = "model.visual.backbone.embeddings.position_embedding";
/// HF vision pre-norm tensor prefix.
pub const HF_INKLING_VISION_LN_PRE: &str = "model.visual.backbone.ln_pre";
/// HF vision projector input weight tensor name.
pub const HF_INKLING_VISION_PROJ_IN: &str = "model.visual.proj_in.weight";
/// HF vision projector output weight tensor name.
pub const HF_INKLING_VISION_PROJ_OUT: &str = "model.visual.proj_out.weight";
/// HF vision backbone layers prefix.
pub const HF_INKLING_VISION_LAYER_PREFIX: &str = "model.visual.backbone.layers";

// --- Inkling-2-Mini exact GGUF tensor name constants (`unsloth/Inkling-2-Mini-GGUF`) ---

/// GGUF block prefix (`blk`).
pub const GGUF_BLK_PREFIX: &str = "blk";
/// GGUF weight suffix (`weight`).
pub const GGUF_SUFFIX_WEIGHT: &str = "weight";
/// GGUF bias suffix (`bias`).
pub const GGUF_SUFFIX_BIAS: &str = "bias";
/// GGUF singular `NVFP4` scale suffix (`scale`).
pub const GGUF_SUFFIX_SCALE: &str = "scale";
/// GGUF global token embedding tensor (`token_embd.weight`).
pub const GGUF_INKLING_TOKEN_EMBD: &str = "token_embd.weight";
/// GGUF global post-embedding norm tensor (`token_embd_norm.weight`).
pub const GGUF_INKLING_TOKEN_EMBD_NORM: &str = "token_embd_norm.weight";
/// GGUF global output projection tensor (`output.weight`).
pub const GGUF_INKLING_OUTPUT: &str = "output.weight";
/// GGUF global final `RMSNorm` tensor (`output_norm.weight`).
pub const GGUF_INKLING_OUTPUT_NORM: &str = "output_norm.weight";
/// GGUF global `AttnRes` output query tensor (`output_res_query.weight`).
pub const GGUF_INKLING_OUTPUT_RES_QUERY: &str = "output_res_query.weight";
/// GGUF per-block attention norm (`attn_norm.weight`).
pub const GGUF_INKLING_ATTN_NORM: &str = "attn_norm.weight";
/// GGUF per-block query projection (`attn_q.weight`).
pub const GGUF_INKLING_ATTN_Q: &str = "attn_q.weight";
/// GGUF per-block key projection (`attn_k.weight`).
pub const GGUF_INKLING_ATTN_K: &str = "attn_k.weight";
/// GGUF per-block value projection (`attn_v.weight`).
pub const GGUF_INKLING_ATTN_V: &str = "attn_v.weight";
/// GGUF per-block attention output gate (`attn_gate.weight`).
pub const GGUF_INKLING_ATTN_GATE: &str = "attn_gate.weight";
/// GGUF per-block attention output projection (`attn_output.weight`).
pub const GGUF_INKLING_ATTN_OUTPUT: &str = "attn_output.weight";
/// GGUF per-block key short-conv weight (`attn_k_conv.weight`).
pub const GGUF_INKLING_ATTN_K_CONV: &str = "attn_k_conv.weight";
/// GGUF per-block value short-conv weight (`attn_v_conv.weight`).
pub const GGUF_INKLING_ATTN_V_CONV: &str = "attn_v_conv.weight";
/// GGUF per-block post-attention short-conv weight (`attn_post_conv.weight`).
pub const GGUF_INKLING_ATTN_POST_CONV: &str = "attn_post_conv.weight";
/// GGUF per-block query L2 clip tensor (`attn_q_clip.weight`).
pub const GGUF_INKLING_ATTN_Q_CLIP: &str = "attn_q_clip.weight";
/// GGUF per-block relative-position query projection (`attn_rel.weight`).
pub const GGUF_INKLING_ATTN_REL: &str = "attn_rel.weight";
/// GGUF per-block relative-position logits projection (`attn_rel_bias.weight`).
pub const GGUF_INKLING_ATTN_REL_BIAS: &str = "attn_rel_bias.weight";
/// GGUF per-block relative-position L2 clip tensor (`attn_rel_clip.weight`).
pub const GGUF_INKLING_ATTN_REL_CLIP: &str = "attn_rel_clip.weight";
/// GGUF per-block attention sink projection (`attn_sink_proj.weight`).
pub const GGUF_INKLING_ATTN_SINK_PROJ: &str = "attn_sink_proj.weight";
/// GGUF per-block `AttnRes` attention query (`attn_res_query.weight`).
pub const GGUF_INKLING_ATTN_RES_QUERY: &str = "attn_res_query.weight";
/// GGUF per-block FFN norm (`ffn_norm.weight`).
pub const GGUF_INKLING_FFN_NORM: &str = "ffn_norm.weight";
/// GGUF per-block `MoE` router gate (`ffn_gate_inp.weight`).
pub const GGUF_INKLING_FFN_GATE_INP: &str = "ffn_gate_inp.weight";
/// GGUF per-block `MoE` router expert probability bias (`exp_probs_b.bias`).
pub const GGUF_INKLING_EXP_PROBS_BIAS: &str = "exp_probs_b.bias";
/// GGUF per-block stacked fused gate+up experts stem (`ffn_gate_up_exps`).
pub const GGUF_INKLING_FFN_GATE_UP_EXPS: &str = "ffn_gate_up_exps";
/// GGUF per-block stacked down experts stem (`ffn_down_exps`).
pub const GGUF_INKLING_FFN_DOWN_EXPS: &str = "ffn_down_exps";
/// GGUF per-block post-FFN short-conv weight (`ffn_post_conv.weight`).
pub const GGUF_INKLING_FFN_POST_CONV: &str = "ffn_post_conv.weight";
/// GGUF per-block `AttnRes` FFN query (`ffn_res_query.weight`).
pub const GGUF_INKLING_FFN_RES_QUERY: &str = "ffn_res_query.weight";
/// GGUF looped-core cross-pass message query (`loop_msg_query.weight`).
pub const GGUF_INKLING_LOOP_MSG_QUERY: &str = "loop_msg_query.weight";
/// GGUF looped-core controller prefix (`loop`).
pub const GGUF_INKLING_LOOP_PREFIX: &str = "loop";
/// GGUF controller suffix for down-projection (`ctrl_down.weight`).
pub const GGUF_INKLING_CTRL_DOWN: &str = "ctrl_down.weight";
/// GGUF controller suffix for forget gate (`ctrl_forget.weight`).
pub const GGUF_INKLING_CTRL_FORGET: &str = "ctrl_forget.weight";
/// GGUF controller suffix for gain gate (`ctrl_gain.weight`).
pub const GGUF_INKLING_CTRL_GAIN: &str = "ctrl_gain.weight";
/// GGUF controller target segment for attention/query (`q`).
pub const GGUF_CTRL_TARGET_Q: &str = "q";
/// GGUF controller target segment for keys (`k`).
pub const GGUF_CTRL_TARGET_K: &str = "k";
/// GGUF controller target segment for values (`v`).
pub const GGUF_CTRL_TARGET_V: &str = "v";
/// GGUF controller target segment for FFN/MLP (`ffn`).
pub const GGUF_CTRL_TARGET_FFN: &str = "ffn";

// --- SenseNova-Loop-9B Hugging Face safetensors constants ---

/// HF prefix for `SenseNova-Loop-9B` language model layers.
pub const HF_SENSENOVA_LAYER_PREFIX: &str = "model.language_model.layers";
/// HF tensor name for `SenseNova-Loop-9B` token embeddings.
pub const HF_SENSENOVA_EMBED: &str = "model.language_model.embed_tokens";
/// HF tensor name for `SenseNova-Loop-9B` final norm.
pub const HF_SENSENOVA_FINAL_NORM: &str = "model.language_model.norm";
/// HF tensor name for `SenseNova-Loop-9B` output head.
pub const HF_SENSENOVA_LM_HEAD: &str = "lm_head";
/// HF tensor name for `SenseNova-Loop-9B` loop gate logits (`model.language_model.loop_gate.logits`).
pub const HF_SENSENOVA_LOOP_GATE_LOGITS: &str = "model.language_model.loop_gate.logits";
/// HF suffix for `SenseNova-Loop-9B` attention `mhc` routing weights.
pub const HF_SENSENOVA_MHC_ATTN: &str = "mhc_attn";
/// HF suffix for `SenseNova-Loop-9B` FFN `mhc` routing weights.
pub const HF_SENSENOVA_MHC_FFN: &str = "mhc_ffn";
/// HF suffix for `SenseNova-Loop-9B` linear attention `in_proj_qkv`.
pub const HF_SENSENOVA_LINEAR_QKV: &str = "linear_attn.in_proj_qkv";
/// HF suffix for `SenseNova-Loop-9B` linear attention `in_proj_a`.
pub const HF_SENSENOVA_LINEAR_A: &str = "linear_attn.in_proj_a";
/// HF suffix for `SenseNova-Loop-9B` linear attention `in_proj_b`.
pub const HF_SENSENOVA_LINEAR_B: &str = "linear_attn.in_proj_b";
/// HF suffix for `SenseNova-Loop-9B` linear attention `in_proj_z`.
pub const HF_SENSENOVA_LINEAR_Z: &str = "linear_attn.in_proj_z";
/// HF suffix for `SenseNova-Loop-9B` linear attention `out_proj`.
pub const HF_SENSENOVA_LINEAR_OUT: &str = "linear_attn.out_proj";
/// HF suffix for `SenseNova-Loop-9B` linear attention `conv1d`.
pub const HF_SENSENOVA_LINEAR_CONV1D: &str = "linear_attn.conv1d";
/// HF suffix for `SenseNova-Loop-9B` linear attention `A_log`.
pub const HF_SENSENOVA_LINEAR_A_LOG: &str = "linear_attn.A_log";
/// HF suffix for `SenseNova-Loop-9B` linear attention `dt_bias`.
pub const HF_SENSENOVA_LINEAR_DT_BIAS: &str = "linear_attn.dt_bias";
/// HF suffix for `SenseNova-Loop-9B` linear attention `norm`.
pub const HF_SENSENOVA_LINEAR_NORM: &str = "linear_attn.norm";

/// Sub-block targeted by a looped-core rank-64 controller in `Inkling-2-Mini`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum InklingControllerTarget {
    /// Attention / query controller (`HF: attn`, `GGUF: q`).
    Attn,
    /// Key controller (`HF: k`, `GGUF: k`).
    Key,
    /// Value controller (`HF: v`, `GGUF: v`).
    Value,
    /// MLP / FFN controller (`HF: mlp`, `GGUF: ffn`).
    Mlp,
}

impl InklingControllerTarget {
    /// Canonical Hugging Face safetensors segment name.
    #[must_use]
    pub const fn hf_segment(self) -> &'static str {
        match self {
            Self::Attn => HF_CTRL_TARGET_ATTN,
            Self::Key => HF_CTRL_TARGET_K,
            Self::Value => HF_CTRL_TARGET_V,
            Self::Mlp => HF_CTRL_TARGET_MLP,
        }
    }

    /// Canonical `GGUF` segment name (`unsloth/Inkling-2-Mini-GGUF`).
    #[must_use]
    pub const fn gguf_segment(self) -> &'static str {
        match self {
            Self::Attn => GGUF_CTRL_TARGET_Q,
            Self::Key => GGUF_CTRL_TARGET_K,
            Self::Value => GGUF_CTRL_TARGET_V,
            Self::Mlp => GGUF_CTRL_TARGET_FFN,
        }
    }
}

/// Architecture-specific `Inkling-2-Mini` tensor roles beyond generic [`TensorRole`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum InklingExtraTensorRole {
    /// Post-embedding `RMSNorm` weight.
    EmbedNorm,
    /// `AttnRes` depth query entering attention for physical layer `usize`.
    AttnResAttnQuery(usize),
    /// `AttnRes` depth query entering MLP for physical layer `usize`.
    AttnResMlpQuery(usize),
    /// Final `AttnRes` depth query before unembedding.
    AttnResOutputQuery,
    /// Middle-cycle cross-pass hidden queries (in GGUF, per core block `loop_msg_query.weight`).
    CrossPassQueries(usize),
    /// Middle-cycle cross-pass KV queries (HF checkpoint tensor).
    CrossPassKvQueries,
    /// Global attention query input norm (`q_input_norm.weight`).
    QInputNorm(usize),
    /// Global attention key input norm (`k_input_norm.weight`).
    KInputNorm(usize),
    /// Global attention value input norm (`v_input_norm.weight`).
    VInputNorm(usize),
    /// Relative-position query projection (`attn.wr_du.weight` / `attn_rel.weight`).
    RelQProj(usize),
    /// Relative-position logits projection (`attn.rel_logits_proj.proj` / `attn_rel_bias.weight`).
    RelLogitsProj(usize),
    /// Explicit attention sink projection (`attn.attn_sink_proj.weight` / `attn_sink_proj.weight`).
    AttnSinkProj(usize),
    /// Attention output gate projection (`attn.gate_attn.weight` / `attn_gate.weight`).
    AttnGateProj(usize),
    /// Query L2 clipping scale (`attn.q_l2_clip.scale` / `attn_q_clip.weight`).
    AttnQClip(usize),
    /// Relative-position L2 clipping scale (`attn.rel_l2_clip.scale` / `attn_rel_clip.weight`).
    AttnRelClip(usize),
    /// Local key short-conv weight (`attn.k_sconv.weight` / `attn_k_conv.weight`).
    KSconvWeight(usize),
    /// Global key short-conv static weight (`attn.k_sconv.static_w`).
    KSconvStaticWeight(usize),
    /// Global key short-conv dynamic weight projection (`attn.k_sconv.weight_proj`).
    KSconvWeightProj(usize),
    /// Local value short-conv weight (`attn.v_sconv.weight` / `attn_v_conv.weight`).
    VSconvWeight(usize),
    /// Global value short-conv static weight (`attn.v_sconv.static_w`).
    VSconvStaticWeight(usize),
    /// Global value short-conv dynamic weight projection (`attn.v_sconv.weight_proj`).
    VSconvWeightProj(usize),
    /// Post-attention short-conv weight (`attn_sconv.weight` / `attn_post_conv.weight`).
    AttnPostSconv(usize),
    /// Post-MLP short-conv weight (`mlp_sconv.weight` / `ffn_post_conv.weight`).
    MlpPostSconv(usize),
    /// Looped-core controller down-projection weight.
    ControllerDown {
        /// Physical layer index (`core_start..core_end`).
        layer: usize,
        /// Target sub-block.
        target: InklingControllerTarget,
    },
    /// Looped-core controller forget-gate weight.
    ControllerForget {
        /// Physical layer index (`core_start..core_end`).
        layer: usize,
        /// Target sub-block.
        target: InklingControllerTarget,
    },
    /// Looped-core controller gain-gate weight.
    ControllerGain {
        /// Physical layer index (`core_start..core_end`).
        layer: usize,
        /// Target sub-block.
        target: InklingControllerTarget,
    },
    /// Stacked gate+up expert `NVFP4` amax tensor (HF safetensors).
    ExpertsW13Amax(usize),
    /// Stacked gate+up expert `NVFP4` outer scale denominator (HF safetensors).
    ExpertsW13OuterScaleDenom(usize),
    /// Stacked down expert `NVFP4` amax tensor (HF safetensors).
    ExpertsW2Amax(usize),
    /// Stacked down expert `NVFP4` outer scale denominator (HF safetensors).
    ExpertsW2OuterScaleDenom(usize),
}

/// Global static [`TensorNamer`] instance for `thinkingmachines/Inkling-2-Mini`.
pub static INKLING_NAMER: InklingNamer = InklingNamer;

/// Checkpoint tensor namer for `thinkingmachines/Inkling-2-Mini` (HF safetensors & `GGUF`).
#[derive(Debug, Clone, Copy, Default)]
pub struct InklingNamer;

impl InklingNamer {
    /// Resolves the Hugging Face safetensors name for an [`InklingExtraTensorRole`].
    #[must_use]
    pub fn extra_name(&self, role: InklingExtraTensorRole) -> TensorName {
        match role {
            InklingExtraTensorRole::EmbedNorm => {
                TensorName::new(HF_INKLING_EMBED_NORM_WEIGHT.to_owned())
            }
            InklingExtraTensorRole::AttnResAttnQuery(l) => {
                TensorName::new(format!("{HF_INKLING_ATTN_RES_ATTN_PREFIX}.{l}"))
            }
            InklingExtraTensorRole::AttnResMlpQuery(l) => {
                TensorName::new(format!("{HF_INKLING_ATTN_RES_MLP_PREFIX}.{l}"))
            }
            InklingExtraTensorRole::AttnResOutputQuery => {
                TensorName::new(HF_INKLING_ATTN_RES_OUTPUT_QUERY.to_owned())
            }
            InklingExtraTensorRole::CrossPassQueries(_) => {
                TensorName::new(HF_INKLING_CROSS_PASS_QUERIES.to_owned())
            }
            InklingExtraTensorRole::CrossPassKvQueries => {
                TensorName::new(HF_INKLING_CROSS_PASS_KV_QUERIES.to_owned())
            }
            InklingExtraTensorRole::QInputNorm(l) => TensorName::new(format!(
                "{HF_INKLING_LAYER_PREFIX}.{l}.{HF_INKLING_Q_INPUT_NORM}.{GGUF_SUFFIX_WEIGHT}"
            )),
            InklingExtraTensorRole::KInputNorm(l) => TensorName::new(format!(
                "{HF_INKLING_LAYER_PREFIX}.{l}.{HF_INKLING_K_INPUT_NORM}.{GGUF_SUFFIX_WEIGHT}"
            )),
            InklingExtraTensorRole::VInputNorm(l) => TensorName::new(format!(
                "{HF_INKLING_LAYER_PREFIX}.{l}.{HF_INKLING_V_INPUT_NORM}.{GGUF_SUFFIX_WEIGHT}"
            )),
            InklingExtraTensorRole::RelQProj(l) => TensorName::new(format!(
                "{HF_INKLING_LAYER_PREFIX}.{l}.{HF_INKLING_ATTN_REL_Q}.{GGUF_SUFFIX_WEIGHT}"
            )),
            InklingExtraTensorRole::RelLogitsProj(l) => TensorName::new(format!(
                "{HF_INKLING_LAYER_PREFIX}.{l}.{HF_INKLING_ATTN_REL_LOGITS_PROJ}"
            )),
            InklingExtraTensorRole::AttnSinkProj(l) => TensorName::new(format!(
                "{HF_INKLING_LAYER_PREFIX}.{l}.{HF_INKLING_ATTN_SINK_PROJ}.{GGUF_SUFFIX_WEIGHT}"
            )),
            InklingExtraTensorRole::AttnGateProj(l) => TensorName::new(format!(
                "{HF_INKLING_LAYER_PREFIX}.{l}.{HF_INKLING_ATTN_GATE}.{GGUF_SUFFIX_WEIGHT}"
            )),
            InklingExtraTensorRole::AttnQClip(l) => TensorName::new(format!(
                "{HF_INKLING_LAYER_PREFIX}.{l}.{HF_INKLING_ATTN_Q_CLIP}"
            )),
            InklingExtraTensorRole::AttnRelClip(l) => TensorName::new(format!(
                "{HF_INKLING_LAYER_PREFIX}.{l}.{HF_INKLING_ATTN_REL_CLIP}"
            )),
            InklingExtraTensorRole::KSconvWeight(l) => TensorName::new(format!(
                "{HF_INKLING_LAYER_PREFIX}.{l}.{HF_INKLING_ATTN_K_SCONV_WEIGHT}"
            )),
            InklingExtraTensorRole::KSconvStaticWeight(l) => TensorName::new(format!(
                "{HF_INKLING_LAYER_PREFIX}.{l}.{HF_INKLING_ATTN_K_SCONV_STATIC}"
            )),
            InklingExtraTensorRole::KSconvWeightProj(l) => TensorName::new(format!(
                "{HF_INKLING_LAYER_PREFIX}.{l}.{HF_INKLING_ATTN_K_SCONV_PROJ}"
            )),
            InklingExtraTensorRole::VSconvWeight(l) => TensorName::new(format!(
                "{HF_INKLING_LAYER_PREFIX}.{l}.{HF_INKLING_ATTN_V_SCONV_WEIGHT}"
            )),
            InklingExtraTensorRole::VSconvStaticWeight(l) => TensorName::new(format!(
                "{HF_INKLING_LAYER_PREFIX}.{l}.{HF_INKLING_ATTN_V_SCONV_STATIC}"
            )),
            InklingExtraTensorRole::VSconvWeightProj(l) => TensorName::new(format!(
                "{HF_INKLING_LAYER_PREFIX}.{l}.{HF_INKLING_ATTN_V_SCONV_PROJ}"
            )),
            InklingExtraTensorRole::AttnPostSconv(l) => TensorName::new(format!(
                "{HF_INKLING_LAYER_PREFIX}.{l}.{HF_INKLING_ATTN_POST_SCONV}"
            )),
            InklingExtraTensorRole::MlpPostSconv(l) => TensorName::new(format!(
                "{HF_INKLING_LAYER_PREFIX}.{l}.{HF_INKLING_MLP_POST_SCONV}"
            )),
            InklingExtraTensorRole::ControllerDown { layer, target } => TensorName::new(format!(
                "{HF_INKLING_LAYER_PREFIX}.{layer}.{HF_INKLING_CONTROLLERS}.{}.{HF_INKLING_CTRL_DOWN}",
                target.hf_segment()
            )),
            InklingExtraTensorRole::ControllerForget { layer, target } => TensorName::new(format!(
                "{HF_INKLING_LAYER_PREFIX}.{layer}.{HF_INKLING_CONTROLLERS}.{}.{HF_INKLING_CTRL_FORGET}",
                target.hf_segment()
            )),
            InklingExtraTensorRole::ControllerGain { layer, target } => TensorName::new(format!(
                "{HF_INKLING_LAYER_PREFIX}.{layer}.{HF_INKLING_CONTROLLERS}.{}.{HF_INKLING_CTRL_GAIN}",
                target.hf_segment()
            )),
            InklingExtraTensorRole::ExpertsW13Amax(l) => TensorName::new(format!(
                "{HF_INKLING_LAYER_PREFIX}.{l}.{HF_INKLING_EXPERTS_W13_AMAX}"
            )),
            InklingExtraTensorRole::ExpertsW13OuterScaleDenom(l) => TensorName::new(format!(
                "{HF_INKLING_LAYER_PREFIX}.{l}.{HF_INKLING_EXPERTS_W13_OUTER_DENOM}"
            )),
            InklingExtraTensorRole::ExpertsW2Amax(l) => TensorName::new(format!(
                "{HF_INKLING_LAYER_PREFIX}.{l}.{HF_INKLING_EXPERTS_W2_AMAX}"
            )),
            InklingExtraTensorRole::ExpertsW2OuterScaleDenom(l) => TensorName::new(format!(
                "{HF_INKLING_LAYER_PREFIX}.{l}.{HF_INKLING_EXPERTS_W2_OUTER_DENOM}"
            )),
        }
    }

    /// Resolves the exact `GGUF` tensor name (`unsloth/Inkling-2-Mini-GGUF`) for an
    /// [`InklingExtraTensorRole`], or `None` for HF-only auxiliary tensors.
    #[must_use]
    pub fn gguf_extra_name(&self, role: InklingExtraTensorRole) -> Option<TensorName> {
        match role {
            InklingExtraTensorRole::EmbedNorm => {
                Some(TensorName::new(GGUF_INKLING_TOKEN_EMBD_NORM.to_owned()))
            }
            InklingExtraTensorRole::AttnResAttnQuery(l) => Some(TensorName::new(format!(
                "{GGUF_BLK_PREFIX}.{l}.{GGUF_INKLING_ATTN_RES_QUERY}"
            ))),
            InklingExtraTensorRole::AttnResMlpQuery(l) => Some(TensorName::new(format!(
                "{GGUF_BLK_PREFIX}.{l}.{GGUF_INKLING_FFN_RES_QUERY}"
            ))),
            InklingExtraTensorRole::AttnResOutputQuery => {
                Some(TensorName::new(GGUF_INKLING_OUTPUT_RES_QUERY.to_owned()))
            }
            InklingExtraTensorRole::CrossPassQueries(l) => Some(TensorName::new(format!(
                "{GGUF_BLK_PREFIX}.{l}.{GGUF_INKLING_LOOP_MSG_QUERY}"
            ))),
            InklingExtraTensorRole::RelQProj(l) => Some(TensorName::new(format!(
                "{GGUF_BLK_PREFIX}.{l}.{GGUF_INKLING_ATTN_REL}"
            ))),
            InklingExtraTensorRole::RelLogitsProj(l) => Some(TensorName::new(format!(
                "{GGUF_BLK_PREFIX}.{l}.{GGUF_INKLING_ATTN_REL_BIAS}"
            ))),
            InklingExtraTensorRole::AttnSinkProj(l) => Some(TensorName::new(format!(
                "{GGUF_BLK_PREFIX}.{l}.{GGUF_INKLING_ATTN_SINK_PROJ}"
            ))),
            InklingExtraTensorRole::AttnGateProj(l) => Some(TensorName::new(format!(
                "{GGUF_BLK_PREFIX}.{l}.{GGUF_INKLING_ATTN_GATE}"
            ))),
            InklingExtraTensorRole::AttnQClip(l) => Some(TensorName::new(format!(
                "{GGUF_BLK_PREFIX}.{l}.{GGUF_INKLING_ATTN_Q_CLIP}"
            ))),
            InklingExtraTensorRole::AttnRelClip(l) => Some(TensorName::new(format!(
                "{GGUF_BLK_PREFIX}.{l}.{GGUF_INKLING_ATTN_REL_CLIP}"
            ))),
            InklingExtraTensorRole::KSconvWeight(l) => Some(TensorName::new(format!(
                "{GGUF_BLK_PREFIX}.{l}.{GGUF_INKLING_ATTN_K_CONV}"
            ))),
            InklingExtraTensorRole::VSconvWeight(l) => Some(TensorName::new(format!(
                "{GGUF_BLK_PREFIX}.{l}.{GGUF_INKLING_ATTN_V_CONV}"
            ))),
            InklingExtraTensorRole::AttnPostSconv(l) => Some(TensorName::new(format!(
                "{GGUF_BLK_PREFIX}.{l}.{GGUF_INKLING_ATTN_POST_CONV}"
            ))),
            InklingExtraTensorRole::MlpPostSconv(l) => Some(TensorName::new(format!(
                "{GGUF_BLK_PREFIX}.{l}.{GGUF_INKLING_FFN_POST_CONV}"
            ))),
            InklingExtraTensorRole::ControllerDown { layer, target } => {
                Some(TensorName::new(format!(
                    "{GGUF_BLK_PREFIX}.{layer}.{GGUF_INKLING_LOOP_PREFIX}_{}_{GGUF_INKLING_CTRL_DOWN}",
                    target.gguf_segment()
                )))
            }
            InklingExtraTensorRole::ControllerForget { layer, target } => {
                Some(TensorName::new(format!(
                    "{GGUF_BLK_PREFIX}.{layer}.{GGUF_INKLING_LOOP_PREFIX}_{}_{GGUF_INKLING_CTRL_FORGET}",
                    target.gguf_segment()
                )))
            }
            InklingExtraTensorRole::ControllerGain { layer, target } => {
                Some(TensorName::new(format!(
                    "{GGUF_BLK_PREFIX}.{layer}.{GGUF_INKLING_LOOP_PREFIX}_{}_{GGUF_INKLING_CTRL_GAIN}",
                    target.gguf_segment()
                )))
            }
            InklingExtraTensorRole::CrossPassKvQueries
            | InklingExtraTensorRole::QInputNorm(_)
            | InklingExtraTensorRole::KInputNorm(_)
            | InklingExtraTensorRole::VInputNorm(_)
            | InklingExtraTensorRole::KSconvStaticWeight(_)
            | InklingExtraTensorRole::KSconvWeightProj(_)
            | InklingExtraTensorRole::VSconvStaticWeight(_)
            | InklingExtraTensorRole::VSconvWeightProj(_)
            | InklingExtraTensorRole::ExpertsW13Amax(_)
            | InklingExtraTensorRole::ExpertsW13OuterScaleDenom(_)
            | InklingExtraTensorRole::ExpertsW2Amax(_)
            | InklingExtraTensorRole::ExpertsW2OuterScaleDenom(_) => None,
        }
    }
}

impl TensorNamer for InklingNamer {
    fn name(&self, role: TensorRole, part: WeightPart) -> Option<TensorName> {
        let part_str = part.as_str();
        match role {
            TensorRole::TokenEmbedding if part == WeightPart::Weight => {
                Some(TensorName::new(HF_INKLING_EMBED_WEIGHT.to_owned()))
            }
            TensorRole::FinalNorm if part == WeightPart::Weight => {
                Some(TensorName::new(HF_INKLING_FINAL_NORM_WEIGHT.to_owned()))
            }
            TensorRole::LmHead if part == WeightPart::Weight => {
                Some(TensorName::new(HF_INKLING_UNEMBED_WEIGHT.to_owned()))
            }
            TensorRole::LayerInputNorm(l) if part == WeightPart::Weight => {
                Some(TensorName::new(format!(
                    "{HF_INKLING_LAYER_PREFIX}.{l}.{HF_INKLING_ATTN_NORM}.{GGUF_SUFFIX_WEIGHT}"
                )))
            }
            TensorRole::LayerPostAttentionNorm(l) if part == WeightPart::Weight => {
                Some(TensorName::new(format!(
                    "{HF_INKLING_LAYER_PREFIX}.{l}.{HF_INKLING_MLP_NORM}.{GGUF_SUFFIX_WEIGHT}"
                )))
            }
            TensorRole::GqaQProj(l) => Some(TensorName::new(format!(
                "{HF_INKLING_LAYER_PREFIX}.{l}.{HF_INKLING_ATTN_Q}.{part_str}"
            ))),
            TensorRole::GqaKProj(l) => Some(TensorName::new(format!(
                "{HF_INKLING_LAYER_PREFIX}.{l}.{HF_INKLING_ATTN_K}.{part_str}"
            ))),
            TensorRole::GqaVProj(l) => Some(TensorName::new(format!(
                "{HF_INKLING_LAYER_PREFIX}.{l}.{HF_INKLING_ATTN_V}.{part_str}"
            ))),
            TensorRole::GqaOProj(l) => Some(TensorName::new(format!(
                "{HF_INKLING_LAYER_PREFIX}.{l}.{HF_INKLING_ATTN_O}.{part_str}"
            ))),
            TensorRole::MoeRouterGate(l) => match part {
                WeightPart::Weight => Some(TensorName::new(format!(
                    "{HF_INKLING_LAYER_PREFIX}.{l}.{HF_INKLING_MLP_GATE}.{GGUF_SUFFIX_WEIGHT}"
                ))),
                WeightPart::Biases => Some(TensorName::new(format!(
                    "{HF_INKLING_LAYER_PREFIX}.{l}.{HF_INKLING_MLP_GATE_BIAS}"
                ))),
                WeightPart::Scales | WeightPart::GIdx => None,
            },
            TensorRole::MoeExpertBias(l)
                if part == WeightPart::Weight || part == WeightPart::Biases =>
            {
                Some(TensorName::new(format!(
                    "{HF_INKLING_LAYER_PREFIX}.{l}.{HF_INKLING_MLP_GATE_BIAS}"
                )))
            }
            TensorRole::MoeExpertsGateProj(l) | TensorRole::MoeExpertsUpProj(l) => match part {
                WeightPart::Weight => Some(TensorName::new(format!(
                    "{HF_INKLING_LAYER_PREFIX}.{l}.{HF_INKLING_EXPERTS_W13_WEIGHT}"
                ))),
                WeightPart::Scales => Some(TensorName::new(format!(
                    "{HF_INKLING_LAYER_PREFIX}.{l}.{HF_INKLING_EXPERTS_W13_SCALE}"
                ))),
                WeightPart::Biases | WeightPart::GIdx => None,
            },
            TensorRole::MoeExpertsDownProj(l) => match part {
                WeightPart::Weight => Some(TensorName::new(format!(
                    "{HF_INKLING_LAYER_PREFIX}.{l}.{HF_INKLING_EXPERTS_W2_WEIGHT}"
                ))),
                WeightPart::Scales => Some(TensorName::new(format!(
                    "{HF_INKLING_LAYER_PREFIX}.{l}.{HF_INKLING_EXPERTS_W2_SCALE}"
                ))),
                WeightPart::Biases | WeightPart::GIdx => None,
            },
            TensorRole::VisionPatchEmbed if part == WeightPart::Weight => {
                Some(TensorName::new(HF_INKLING_VISION_PATCH_EMBED.to_owned()))
            }
            TensorRole::VisionPosEmbed if part == WeightPart::Weight => {
                Some(TensorName::new(HF_INKLING_VISION_POS_EMBED.to_owned()))
            }
            TensorRole::VisionMergerNorm => {
                let suffix = match part {
                    WeightPart::Weight => GGUF_SUFFIX_WEIGHT,
                    WeightPart::Biases => GGUF_SUFFIX_BIAS,
                    WeightPart::Scales | WeightPart::GIdx => return None,
                };
                Some(TensorName::new(format!(
                    "{HF_INKLING_VISION_LN_PRE}.{suffix}"
                )))
            }
            TensorRole::VisionMergerMlp0 if part == WeightPart::Weight => {
                Some(TensorName::new(HF_INKLING_VISION_PROJ_IN.to_owned()))
            }
            TensorRole::VisionMergerProj if part == WeightPart::Weight => {
                Some(TensorName::new(HF_INKLING_VISION_PROJ_OUT.to_owned()))
            }
            TensorRole::VisionLayerInputNorm(l) => {
                let suffix = match part {
                    WeightPart::Weight => GGUF_SUFFIX_WEIGHT,
                    WeightPart::Biases => GGUF_SUFFIX_BIAS,
                    WeightPart::Scales | WeightPart::GIdx => return None,
                };
                Some(TensorName::new(format!(
                    "{HF_INKLING_VISION_LAYER_PREFIX}.{l}.ln_1.{suffix}"
                )))
            }
            TensorRole::VisionLayerPostAttentionNorm(l) => {
                let suffix = match part {
                    WeightPart::Weight => GGUF_SUFFIX_WEIGHT,
                    WeightPart::Biases => GGUF_SUFFIX_BIAS,
                    WeightPart::Scales | WeightPart::GIdx => return None,
                };
                Some(TensorName::new(format!(
                    "{HF_INKLING_VISION_LAYER_PREFIX}.{l}.ln_2.{suffix}"
                )))
            }
            _ => None,
        }
    }

    fn gguf_name(&self, role: TensorRole, part: WeightPart) -> Option<TensorName> {
        match role {
            TensorRole::TokenEmbedding if part == WeightPart::Weight => {
                Some(TensorName::new(GGUF_INKLING_TOKEN_EMBD.to_owned()))
            }
            TensorRole::FinalNorm if part == WeightPart::Weight => {
                Some(TensorName::new(GGUF_INKLING_OUTPUT_NORM.to_owned()))
            }
            TensorRole::LmHead if part == WeightPart::Weight => {
                Some(TensorName::new(GGUF_INKLING_OUTPUT.to_owned()))
            }
            TensorRole::LayerInputNorm(l) if part == WeightPart::Weight => Some(TensorName::new(
                format!("{GGUF_BLK_PREFIX}.{l}.{GGUF_INKLING_ATTN_NORM}"),
            )),
            TensorRole::LayerPostAttentionNorm(l) if part == WeightPart::Weight => Some(
                TensorName::new(format!("{GGUF_BLK_PREFIX}.{l}.{GGUF_INKLING_FFN_NORM}")),
            ),
            TensorRole::GqaQProj(l) if part == WeightPart::Weight => Some(TensorName::new(
                format!("{GGUF_BLK_PREFIX}.{l}.{GGUF_INKLING_ATTN_Q}"),
            )),
            TensorRole::GqaKProj(l) if part == WeightPart::Weight => Some(TensorName::new(
                format!("{GGUF_BLK_PREFIX}.{l}.{GGUF_INKLING_ATTN_K}"),
            )),
            TensorRole::GqaVProj(l) if part == WeightPart::Weight => Some(TensorName::new(
                format!("{GGUF_BLK_PREFIX}.{l}.{GGUF_INKLING_ATTN_V}"),
            )),
            TensorRole::GqaOProj(l) if part == WeightPart::Weight => Some(TensorName::new(
                format!("{GGUF_BLK_PREFIX}.{l}.{GGUF_INKLING_ATTN_OUTPUT}"),
            )),
            TensorRole::MoeRouterGate(l) if part == WeightPart::Weight => Some(TensorName::new(
                format!("{GGUF_BLK_PREFIX}.{l}.{GGUF_INKLING_FFN_GATE_INP}"),
            )),
            TensorRole::MoeExpertBias(l)
                if part == WeightPart::Weight || part == WeightPart::Biases =>
            {
                Some(TensorName::new(format!(
                    "{GGUF_BLK_PREFIX}.{l}.{GGUF_INKLING_EXP_PROBS_BIAS}"
                )))
            }
            TensorRole::MoeExpertsGateProj(l) | TensorRole::MoeExpertsUpProj(l) => match part {
                WeightPart::Weight => Some(TensorName::new(format!(
                    "{GGUF_BLK_PREFIX}.{l}.{GGUF_INKLING_FFN_GATE_UP_EXPS}.{GGUF_SUFFIX_WEIGHT}"
                ))),
                WeightPart::Scales => Some(TensorName::new(format!(
                    "{GGUF_BLK_PREFIX}.{l}.{GGUF_INKLING_FFN_GATE_UP_EXPS}.{GGUF_SUFFIX_SCALE}"
                ))),
                WeightPart::Biases | WeightPart::GIdx => None,
            },
            TensorRole::MoeExpertsDownProj(l) => match part {
                WeightPart::Weight => Some(TensorName::new(format!(
                    "{GGUF_BLK_PREFIX}.{l}.{GGUF_INKLING_FFN_DOWN_EXPS}.{GGUF_SUFFIX_WEIGHT}"
                ))),
                WeightPart::Scales => Some(TensorName::new(format!(
                    "{GGUF_BLK_PREFIX}.{l}.{GGUF_INKLING_FFN_DOWN_EXPS}.{GGUF_SUFFIX_SCALE}"
                ))),
                WeightPart::Biases | WeightPart::GIdx => None,
            },
            other => default_gguf_tensor_name(other, part),
        }
    }
}

/// Architecture-specific `SenseNova-Loop-9B` tensor roles beyond generic [`TensorRole`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SenseNovaLoopExtraRole {
    /// Loop gate logits (`model.language_model.loop_gate.logits`).
    LoopGateLogits,
    /// Attention manifold hyper-connection routing weight/bias.
    MhcAttn(usize),
    /// FFN manifold hyper-connection routing weight/bias.
    MhcFfn(usize),
}

/// Global static [`TensorNamer`] instance for `sensenova/SenseNova-Loop-9B`.
pub static SENSENOVA_LOOP_NAMER: SenseNovaLoopNamer = SenseNovaLoopNamer;

/// Checkpoint tensor namer for `sensenova/SenseNova-Loop-9B` (`model.language_model.*`).
#[derive(Debug, Clone, Copy, Default)]
pub struct SenseNovaLoopNamer;

impl SenseNovaLoopNamer {
    /// Resolves the Hugging Face safetensors name for a [`SenseNovaLoopExtraRole`].
    #[must_use]
    pub fn extra_name(&self, role: SenseNovaLoopExtraRole, part: WeightPart) -> Option<TensorName> {
        let suffix = match part {
            WeightPart::Weight => GGUF_SUFFIX_WEIGHT,
            WeightPart::Biases => GGUF_SUFFIX_BIAS,
            WeightPart::Scales | WeightPart::GIdx => return None,
        };
        match role {
            SenseNovaLoopExtraRole::LoopGateLogits if part == WeightPart::Weight => {
                Some(TensorName::new(HF_SENSENOVA_LOOP_GATE_LOGITS.to_owned()))
            }
            SenseNovaLoopExtraRole::LoopGateLogits => None,
            SenseNovaLoopExtraRole::MhcAttn(l) => Some(TensorName::new(format!(
                "{HF_SENSENOVA_LAYER_PREFIX}.{l}.{HF_SENSENOVA_MHC_ATTN}.{suffix}"
            ))),
            SenseNovaLoopExtraRole::MhcFfn(l) => Some(TensorName::new(format!(
                "{HF_SENSENOVA_LAYER_PREFIX}.{l}.{HF_SENSENOVA_MHC_FFN}.{suffix}"
            ))),
        }
    }
}

impl TensorNamer for SenseNovaLoopNamer {
    fn name(&self, role: TensorRole, part: WeightPart) -> Option<TensorName> {
        let suffix = match part {
            WeightPart::Weight => GGUF_SUFFIX_WEIGHT,
            WeightPart::Biases => GGUF_SUFFIX_BIAS,
            WeightPart::Scales | WeightPart::GIdx => part.as_str(),
        };
        match role {
            TensorRole::TokenEmbedding => {
                Some(TensorName::new(format!("{HF_SENSENOVA_EMBED}.{suffix}")))
            }
            TensorRole::FinalNorm => Some(TensorName::new(format!(
                "{HF_SENSENOVA_FINAL_NORM}.{suffix}"
            ))),
            TensorRole::LmHead => Some(TensorName::new(format!("{HF_SENSENOVA_LM_HEAD}.{suffix}"))),
            TensorRole::LayerInputNorm(l) => Some(TensorName::new(format!(
                "{HF_SENSENOVA_LAYER_PREFIX}.{l}.input_layernorm.{suffix}"
            ))),
            TensorRole::LayerPostAttentionNorm(l) => Some(TensorName::new(format!(
                "{HF_SENSENOVA_LAYER_PREFIX}.{l}.post_attention_layernorm.{suffix}"
            ))),
            TensorRole::GqaQProj(l) => Some(TensorName::new(format!(
                "{HF_SENSENOVA_LAYER_PREFIX}.{l}.self_attn.q_proj.{suffix}"
            ))),
            TensorRole::GqaKProj(l) => Some(TensorName::new(format!(
                "{HF_SENSENOVA_LAYER_PREFIX}.{l}.self_attn.k_proj.{suffix}"
            ))),
            TensorRole::GqaVProj(l) => Some(TensorName::new(format!(
                "{HF_SENSENOVA_LAYER_PREFIX}.{l}.self_attn.v_proj.{suffix}"
            ))),
            TensorRole::GqaOProj(l) => Some(TensorName::new(format!(
                "{HF_SENSENOVA_LAYER_PREFIX}.{l}.self_attn.o_proj.{suffix}"
            ))),
            TensorRole::KdaQkvProj(l) => Some(TensorName::new(format!(
                "{HF_SENSENOVA_LAYER_PREFIX}.{l}.{HF_SENSENOVA_LINEAR_QKV}.{suffix}"
            ))),
            TensorRole::KdaFProj(l) => Some(TensorName::new(format!(
                "{HF_SENSENOVA_LAYER_PREFIX}.{l}.{HF_SENSENOVA_LINEAR_A}.{suffix}"
            ))),
            TensorRole::KdaBProj(l) => Some(TensorName::new(format!(
                "{HF_SENSENOVA_LAYER_PREFIX}.{l}.{HF_SENSENOVA_LINEAR_B}.{suffix}"
            ))),
            TensorRole::KdaGProj(l) => Some(TensorName::new(format!(
                "{HF_SENSENOVA_LAYER_PREFIX}.{l}.{HF_SENSENOVA_LINEAR_Z}.{suffix}"
            ))),
            TensorRole::KdaOProj(l) => Some(TensorName::new(format!(
                "{HF_SENSENOVA_LAYER_PREFIX}.{l}.{HF_SENSENOVA_LINEAR_OUT}.{suffix}"
            ))),
            TensorRole::KdaConv1d(l) => Some(TensorName::new(format!(
                "{HF_SENSENOVA_LAYER_PREFIX}.{l}.{HF_SENSENOVA_LINEAR_CONV1D}.{suffix}"
            ))),
            TensorRole::KdaALog(l) if part == WeightPart::Weight => Some(TensorName::new(format!(
                "{HF_SENSENOVA_LAYER_PREFIX}.{l}.{HF_SENSENOVA_LINEAR_A_LOG}"
            ))),
            TensorRole::KdaDtBias(l)
                if part == WeightPart::Weight || part == WeightPart::Biases =>
            {
                Some(TensorName::new(format!(
                    "{HF_SENSENOVA_LAYER_PREFIX}.{l}.{HF_SENSENOVA_LINEAR_DT_BIAS}"
                )))
            }
            TensorRole::KdaONorm(l) => Some(TensorName::new(format!(
                "{HF_SENSENOVA_LAYER_PREFIX}.{l}.{HF_SENSENOVA_LINEAR_NORM}.{suffix}"
            ))),
            TensorRole::DenseGateProj(l) => Some(TensorName::new(format!(
                "{HF_SENSENOVA_LAYER_PREFIX}.{l}.mlp.gate_proj.{suffix}"
            ))),
            TensorRole::DenseUpProj(l) => Some(TensorName::new(format!(
                "{HF_SENSENOVA_LAYER_PREFIX}.{l}.mlp.up_proj.{suffix}"
            ))),
            TensorRole::DenseDownProj(l) => Some(TensorName::new(format!(
                "{HF_SENSENOVA_LAYER_PREFIX}.{l}.mlp.down_proj.{suffix}"
            ))),
            _ => None,
        }
    }
}

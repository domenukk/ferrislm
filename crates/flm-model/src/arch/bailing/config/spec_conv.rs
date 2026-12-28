//! Bidirectional [`BailingConfig`] <-> [`ModelSpec`] conversion and `NextN` MTP wiring.

use std::collections::HashMap;

use flm_common::{
    ActKind, ArchId, ArchQuirks, AttentionSpec, DType, DenseMlpSpec, Dims, Error, ExpertCount,
    ExpertLayout, HeadCount, KdaSpec, MlaSpec, MlpKind, MlpSpec, ModelSpec, MoeSpec, NormKind,
    NormSpec, QuantConfig, QuantScheme, ResidencyPolicy, Result, RopeScaling, RopeSpec, RopeStyle,
    RoutingSpec, SharedExpertSpec, SigmoidGroupTopKSpec, StreamOptions, TokenId,
};

use super::{
    ARCH_ID_BAILING, BailingConfig, DEFAULT_BAILING_HIDDEN_ACT, DEFAULT_BAILING_TOPK_METHOD,
    DEFAULT_CONV_KERNEL_SIZE, DEFAULT_HIDDEN_CLIP, DEFAULT_QUANT_GROUP_SIZE,
    DEFAULT_RESIDENCY_SLOTS, FIELD_ROPE_SCALING, QUANT_BITS_8, QUANT_METHOD_FP8,
    QUANT_METHOD_FP8_E4M3, default_kda_lower_bound,
};
use crate::arch::registry::ArchError;

const DEFAULT_BAILING_DTYPE: &str = "bfloat16";
const DEFAULT_BAILING_QUANT_MODE: &str = "affine";
const DEFAULT_BAILING_QUANT_BITS: usize = 4;
const SCORE_SIGMOID: &str = "sigmoid";
const SCORE_SOFTMAX: &str = "softmax";
const DEFAULT_BAILING_KDA_FALLBACK_BOUND: f32 = -5.0;
const DEFAULT_BAILING_RMS_EPS_F32: f32 = 1e-5;
const DEFAULT_BAILING_RMS_EPS_F64: f64 = 1e-5;
const DEFAULT_BAILING_ROPE_THETA_F64: f64 = 10_000.0;
const DEFAULT_SPEC_FALLBACK_HEADS: usize = 32;
const DEFAULT_SPEC_FALLBACK_HEAD_DIM: usize = 128;
const DEFAULT_BAILING_HIDDEN_SIZE: usize = 4096;
const DEFAULT_BAILING_INTERMEDIATE_SIZE: usize = 11_008;
const DEFAULT_BAILING_MAX_POS: usize = 8192;
const DEFAULT_BAILING_VOCAB_SIZE: usize = 32_000;

impl BailingConfig {
    fn build_attn_specs(&self) -> Vec<AttentionSpec> {
        let conv_k_size = if self.short_conv_kernel_size > 0 {
            self.short_conv_kernel_size
        } else {
            DEFAULT_CONV_KERNEL_SIZE
        };
        let conv_dim = self.num_attention_heads * self.head_dim;

        let kda_spec = AttentionSpec::Kda(KdaSpec {
            num_heads: HeadCount::new(self.num_attention_heads),
            head_dim: self.head_dim,
            conv_kernel_size: conv_k_size,
            conv_dim,
        });

        let mla_spec = AttentionSpec::Mla(MlaSpec {
            q_lora_rank: self.q_lora_rank,
            kv_lora_rank: self.kv_lora_rank,
            qk_nope_head_dim: self.qk_nope_head_dim,
            qk_rope_head_dim: self.qk_rope_head_dim,
            v_head_dim: self.v_head_dim,
            num_heads: HeadCount::new(self.num_attention_heads),
        });

        vec![kda_spec, mla_spec]
    }

    fn build_mlp_specs(&self) -> Vec<MlpSpec> {
        let dense_spec = MlpSpec::Dense(DenseMlpSpec {
            intermediate: self.intermediate_size,
            act: ActKind::Silu,
        });

        let routing = if self.is_softmax_routing() {
            RoutingSpec::SoftmaxTopK(Box::new(flm_common::SoftmaxTopKSpec {
                norm_topk: self.norm_topk_prob,
            }))
        } else {
            RoutingSpec::SigmoidGroupTopK(Box::new(SigmoidGroupTopKSpec {
                n_group: self.n_group,
                topk_group: self.topk_group,
                expert_bias: self.moe_router_enable_expert_bias,
                scaling: flm_common::sampling::f64_to_f32_lossy(self.routed_scaling_factor, 1.0),
                norm_topk: self.norm_topk_prob,
            }))
        };

        let moe_spec = MlpSpec::Moe(MoeSpec {
            n_routed: ExpertCount::new(self.num_experts),
            top_k: ExpertCount::new(self.num_experts_per_tok),
            shared: Some(SharedExpertSpec {
                intermediate: self.moe_shared_expert_intermediate_size,
                gated: false,
            }),
            intermediate: self.moe_intermediate_size,
            act: ActKind::Silu,
            routing,
            layout: ExpertLayout::ContiguousBundle,
        });

        vec![dense_spec, moe_spec]
    }

    fn build_rope_spec_checked(&self) -> std::result::Result<RopeSpec, ArchError> {
        let theta = match self.rope_parameters.as_ref().and_then(|r| r.rope_theta) {
            Some(explicit) => explicit,
            None => self.rope_theta,
        };
        let scaling = match self.rope_scaling.as_ref() {
            Some(scaling_map) => {
                RopeScaling::from_hf_parameters(scaling_map, self.max_position_embeddings).map_err(
                    |err| ArchError::UnsupportedFeature {
                        arch: ARCH_ID_BAILING,
                        feature: FIELD_ROPE_SCALING.to_owned(),
                        value: err.to_string(),
                    },
                )?
            }
            None => RopeScaling::None,
        };

        Ok(RopeSpec {
            theta,
            style: if self.rope_interleave {
                RopeStyle::Interleaved
            } else {
                RopeStyle::Neox
            },
            partial_rotary_factor: self.partial_rotary_factor,
            scaling,
        })
    }

    fn resolve_quant_scheme(&self) -> QuantScheme {
        match self.quant_config() {
            None => QuantScheme::Affine4Bit {
                group_size: DEFAULT_QUANT_GROUP_SIZE,
            },
            Some(q)
                if q.mode.eq_ignore_ascii_case(QUANT_METHOD_FP8)
                    || q.mode.eq_ignore_ascii_case(QUANT_METHOD_FP8_E4M3) =>
            {
                QuantScheme::Fp8E4m3 {
                    block_size: q.group_size,
                }
            }
            Some(q) if q.bits == QUANT_BITS_8 => QuantScheme::Affine8Bit {
                group_size: q.group_size,
            },
            Some(q) => QuantScheme::Affine4Bit {
                group_size: q.group_size,
            },
        }
    }

    fn build_quirks(&self) -> ArchQuirks {
        let pregate_inference = match (self.pregate_enabled, self.pregate_inference) {
            (Some(v), _) | (None, Some(v)) => v,
            (None, None) => true,
        };
        ArchQuirks {
            hidden_clip: Some(DEFAULT_HIDDEN_CLIP),
            first_token_greedy: true,
            router_dtype: DType::BF16,
            pregate_inference,
            skip_prefill_router: false,
            kda_lower_bound: if self.kda_safe_gate {
                Some(flm_common::sampling::f64_to_f32_lossy(
                    self.kda_lower_bound,
                    DEFAULT_BAILING_KDA_FALLBACK_BOUND,
                ))
            } else {
                None
            },
            scaling: None,
        }
    }

    /// Fallibly convert this `BailingConfig` into the architecture-neutral canonical `ModelSpec`.
    ///
    /// # Errors
    /// Returns [`ArchError`] if `rope_scaling` contains an unsupported or malformed configuration.
    pub fn try_to_spec(&self) -> std::result::Result<ModelSpec, ArchError> {
        if let Some(spec) = &self.cached_spec {
            if spec.arch != ArchId::BAILING {
                let mut out = spec.clone();
                out.dims.max_position_embeddings = self.max_position_embeddings;
                out.dims.vocab_size = self.vocab_size;
                out.dims.hidden_size = self.hidden_size;
                return Ok(out);
            }
            if spec.dims.max_position_embeddings == self.max_position_embeddings
                && spec.dims.num_hidden_layers == self.num_hidden_layers
                && spec.dims.vocab_size == self.vocab_size
                && spec.dims.hidden_size == self.hidden_size
                && spec.mlp_cfgs.iter().all(|m| match m {
                    MlpSpec::Moe(moe) => {
                        moe.n_routed.get() == self.num_experts
                            && moe.top_k.get() == self.num_experts_per_tok
                            && moe.intermediate == self.moe_intermediate_size
                    }
                    MlpSpec::Dense(d) => d.intermediate == self.intermediate_size,
                })
            {
                return Ok(spec.clone());
            }
        }
        let arch = ArchId::BAILING;
        let dims = Dims {
            hidden_size: self.hidden_size,
            vocab_size: self.vocab_size,
            num_hidden_layers: self.num_hidden_layers,
            max_position_embeddings: self.max_position_embeddings,
            tie_word_embeddings: self.tie_word_embeddings,
        };
        let layers = self.layer_plans();
        let attn_cfgs = self.build_attn_specs();
        let mlp_cfgs = self.build_mlp_specs();
        let rope = self.build_rope_spec_checked()?;
        let norm = NormSpec {
            eps: self.rms_norm_eps,
            kind: NormKind::RmsNorm,
        };
        let quant = self.resolve_quant_scheme();
        let residency =
            ResidencyPolicy::StreamedExperts(StreamOptions::with_slots(DEFAULT_RESIDENCY_SLOTS));
        let quirks = self.build_quirks();

        Ok(ModelSpec {
            arch,
            dims,
            layers,
            attn_cfgs,
            mlp_cfgs,
            rope,
            norm,
            quant,
            residency,
            quirks,
        })
    }

    /// Convert this `BailingConfig` into the architecture-neutral canonical `ModelSpec`.
    #[must_use]
    pub fn to_spec(&self) -> ModelSpec {
        match self.try_to_spec() {
            Ok(spec) => spec,
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    "BailingConfig::to_spec invoked with unvalidated rope_scaling; use try_to_spec or validate_supported"
                );
                let mut unscaled = self.clone();
                unscaled.rope_scaling = None;
                match unscaled.try_to_spec() {
                    Ok(spec) => spec,
                    Err(inner_err) => {
                        tracing::error!(error = %inner_err, "unexpected BailingConfig::try_to_spec failure without rope_scaling");
                        ModelSpec {
                            arch: ArchId::BAILING,
                            dims: Dims {
                                hidden_size: self.hidden_size,
                                vocab_size: self.vocab_size,
                                num_hidden_layers: self.num_hidden_layers,
                                max_position_embeddings: self.max_position_embeddings,
                                tie_word_embeddings: self.tie_word_embeddings,
                            },
                            layers: self.layer_plans(),
                            attn_cfgs: self.build_attn_specs(),
                            mlp_cfgs: self.build_mlp_specs(),
                            rope: RopeSpec {
                                theta: self.rope_theta,
                                style: if self.rope_interleave {
                                    RopeStyle::Interleaved
                                } else {
                                    RopeStyle::Neox
                                },
                                partial_rotary_factor: self.partial_rotary_factor,
                                scaling: RopeScaling::None,
                            },
                            norm: NormSpec {
                                eps: self.rms_norm_eps,
                                kind: NormKind::RmsNorm,
                            },
                            quant: self.resolve_quant_scheme(),
                            residency: ResidencyPolicy::StreamedExperts(StreamOptions::with_slots(
                                DEFAULT_RESIDENCY_SLOTS,
                            )),
                            quirks: self.build_quirks(),
                        }
                    }
                }
            }
        }
    }

    fn apply_spec_dims(&mut self, spec: &ModelSpec) {
        let (num_attention_heads, num_key_value_heads, head_dim, qk_head_dim, v_head_dim) =
            extract_spec_attn_dims(spec);
        let mlp_dims = extract_spec_mlp_dims(spec);
        let quant_group_size = match spec.quant {
            QuantScheme::Affine4Bit { group_size }
            | QuantScheme::Affine8Bit { group_size }
            | QuantScheme::Gptq4 { group_size, .. }
            | QuantScheme::Awq4 { group_size } => group_size,
            QuantScheme::Plain { .. }
            | QuantScheme::Mxfp4
            | QuantScheme::Fp8E4m3 { .. }
            | QuantScheme::Q4K
            | QuantScheme::Iq4Nl
            | QuantScheme::Q6K
            | QuantScheme::Q5K
            | QuantScheme::Q3K
            | QuantScheme::Q2K
            | QuantScheme::Iq4Xs => DEFAULT_QUANT_GROUP_SIZE,
        };

        self.architectures = vec![spec.arch.to_string()];
        self.model_type = Some(spec.arch.to_string());
        self.dtype = Some(DEFAULT_BAILING_DTYPE.to_owned());
        self.torch_dtype = Some(DEFAULT_BAILING_DTYPE.to_owned());
        self.head_dim = head_dim;
        self.hidden_size = spec.dims.hidden_size;
        self.intermediate_size = mlp_dims.intermediate_size;
        self.moe_intermediate_size = mlp_dims.moe_intermediate_size;
        self.moe_shared_expert_intermediate_size = mlp_dims.shared_intermediate_size;
        self.num_attention_heads = num_attention_heads;
        self.num_experts = mlp_dims.num_experts;
        self.num_experts_per_tok = mlp_dims.num_experts_per_tok;
        self.n_group = mlp_dims.n_group;
        self.topk_group = mlp_dims.topk_group;
        self.routed_scaling_factor = mlp_dims.routed_scaling_factor;
        self.norm_topk_prob = mlp_dims.norm_topk_prob;
        self.score_function = mlp_dims.score_function;
        self.first_k_dense_replace = mlp_dims.first_k_dense_replace;
        self.num_hidden_layers = spec.dims.num_hidden_layers;
        self.max_position_embeddings = spec.dims.max_position_embeddings;
        self.num_key_value_heads = num_key_value_heads;
        self.qk_head_dim = qk_head_dim;
        self.rms_norm_eps = spec.norm.eps;
        self.rope_interleave = spec.rope.style == RopeStyle::Interleaved;
        self.rope_theta = spec.rope.theta;
        self.rotary_dim = head_dim;
        self.tie_word_embeddings = spec.dims.tie_word_embeddings;
        self.v_head_dim = v_head_dim;
        self.vocab_size = spec.dims.vocab_size;
        self.quantization = Some(QuantConfig {
            group_size: quant_group_size,
            bits: DEFAULT_BAILING_QUANT_BITS,
            mode: DEFAULT_BAILING_QUANT_MODE.to_owned(),
        });
    }

    /// Create a `BailingConfig` from a general `ModelSpec`.
    #[must_use]
    pub fn from_spec(spec: &ModelSpec) -> Self {
        let mut cfg = default_bailing_config();
        cfg.apply_spec_dims(spec);
        cfg.model_type = Some(spec.arch.as_str().to_owned());
        cfg.cached_spec = Some(spec.clone());
        cfg
    }

    /// Return the `model.layers.<N>.nextn.*` tensor names when `num_nextn_predict_layers >= 1` (`L110.J.1`).
    #[must_use]
    pub fn mtp_tensor_names(&self) -> Option<crate::modules::mtp::MtpTensorNames> {
        if self.num_nextn_predict_layers.is_some_and(|n| n >= 1) {
            Some(crate::modules::mtp::MtpTensorNames::for_nextn_layer(
                self.num_hidden_layers,
            ))
        } else {
            None
        }
    }

    /// Build the validated [`crate::modules::mtp::MtpModule`] for this `BailingConfig` when
    /// `num_nextn_predict_layers >= 1` (`L110.J.1`, `L179.C`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if `hidden_size` or `vocab_size` is `0`, or if any required
    /// `nextn.*` tensor is missing or mis-sized.
    pub fn build_mtp_module<S: std::hash::BuildHasher>(
        &self,
        tensors: &HashMap<String, Vec<f32>, S>,
    ) -> Result<Option<crate::modules::mtp::MtpModule>> {
        let Some(names) = self.mtp_tensor_names() else {
            return Ok(None);
        };
        if self.hidden_size == 0 || self.vocab_size == 0 {
            return Err(Error::Config(
                "Bailing NextN MTP config requires non-zero 'hidden_size' and 'vocab_size'"
                    .to_owned(),
            ));
        }
        let cfg = crate::modules::mtp::MtpConfig {
            d_model: self.hidden_size,
            vocab_size: self.vocab_size,
            num_heads: self.num_attention_heads.max(1),
            intermediate_size: self.intermediate_size.max(self.hidden_size),
            rms_norm_eps: flm_common::sampling::f64_to_f32_lossy(
                self.rms_norm_eps,
                DEFAULT_BAILING_RMS_EPS_F32,
            ),
            rope_theta: flm_common::sampling::f64_to_f32_lossy(
                self.rope_theta,
                crate::modules::mtp::DEFAULT_MTP_ROPE_THETA,
            ),
        };
        crate::modules::mtp::MtpModule::try_from_checkpoint_tensors(cfg, &names, tensors).map(Some)
    }
}

fn default_bailing_config() -> BailingConfig {
    BailingConfig {
        architectures: Vec::new(),
        attention_dropout: 0.0,
        auto_map: None,
        dtype: None,
        embedding_dropout: 0.0,
        eos_token_id: TokenId::new(0),
        expert_swiglu_limit_list: None,
        first_k_dense_replace: 0,
        gated_attention_proj_granularity_type: None,
        group_norm_size: 1,
        head_dim: DEFAULT_SPEC_FALLBACK_HEAD_DIM,
        hidden_act: DEFAULT_BAILING_HIDDEN_ACT.to_owned(),
        hidden_size: DEFAULT_BAILING_HIDDEN_SIZE,
        initializer_range: 0.0,
        intermediate_size: DEFAULT_BAILING_INTERMEDIATE_SIZE,
        kda_lower_bound: default_kda_lower_bound(),
        kda_safe_gate: false,
        kv_lora_rank: 0,
        layer_group_size: 1,
        linear_silu: false,
        max_position_embeddings: DEFAULT_BAILING_MAX_POS,
        max_window_layers: 0,
        model_type: None,
        moe_intermediate_size: 0,
        moe_router_enable_expert_bias: false,
        moe_shared_expert_intermediate_size: 0,
        mrope_section: None,
        mtp_loss_scaling_factor: None,
        mtp_use_kda: None,
        n_group: 1,
        no_kda_lora: false,
        norm_query_embeds: None,
        norm_topk_prob: false,
        num_attention_heads: DEFAULT_SPEC_FALLBACK_HEADS,
        num_experts: 0,
        num_experts_per_tok: 0,
        num_hidden_layers: DEFAULT_SPEC_FALLBACK_HEADS,
        num_key_value_heads: DEFAULT_SPEC_FALLBACK_HEADS,
        num_kv_heads_for_linear_attn: None,
        num_nextn_predict_layers: None,
        num_shared_experts: 1,
        output_dropout: 0.0,
        output_router_logits: None,
        pad_token_id: None,
        partial_rotary_factor: 0.0,
        pregate_cross_token: None,
        pregate_enabled: None,
        pregate_hidden: None,
        pregate_inference: None,
        pregate_init_router: None,
        pregate_opd_ce_weight: None,
        pregate_opd_strategy: None,
        pregate_opd_temperature: None,
        pregate_opd_topk: None,
        pregate_opd_weight: None,
        pregate_opd_weight_mode: None,
        pregate_shallow_hidden: None,
        pregate_shallow_layers: None,
        pregate_shallow_loss_weight: None,
        pregate_start_layer: None,
        pregate_use_prev_token: None,
        pregate_use_prev_topk: None,
        q_lora_rank: 0,
        qk_head_dim: DEFAULT_SPEC_FALLBACK_HEAD_DIM,
        qk_nope_head_dim: 0,
        qk_rope_head_dim: 0,
        rms_norm_eps: DEFAULT_BAILING_RMS_EPS_F64,
        rope_interleave: false,
        rope_parameters: None,
        rope_scaling: None,
        rope_theta: DEFAULT_BAILING_ROPE_THETA_F64,
        rotary_dim: DEFAULT_SPEC_FALLBACK_HEAD_DIM,
        routed_scaling_factor: 1.0,
        router_dtype: None,
        scale_router_input: None,
        score_function: SCORE_SIGMOID.to_owned(),
        scoring_func: None,
        seq_aux: None,
        share_expert_swiglu_limit_list: None,
        short_conv_kernel_size: 0,
        tie_word_embeddings: false,
        topk_group: 1,
        topk_method: DEFAULT_BAILING_TOPK_METHOD.to_owned(),
        torch_dtype: None,
        transformers_version: None,
        up_proj_norm: false,
        use_bias: false,
        use_cache: false,
        use_kda_lora: None,
        use_mla_nope: None,
        use_ngpt: None,
        use_qk_norm: false,
        use_qkv_bias: None,
        v_head_dim: DEFAULT_SPEC_FALLBACK_HEAD_DIM,
        use_attention_residual: None,
        attention_residual_block_size: None,
        attn_res_split_attn_mlp: None,
        use_latent_moe: None,
        latent_moe_scale_factor: None,
        latent_moe_route_on_latent: None,
        use_power_adaptive_activation: None,
        power_adaptive_m: None,
        value_norm: None,
        vocab_size: DEFAULT_BAILING_VOCAB_SIZE,
        quantization: None,
        quantization_config: None,
        cached_spec: None,
    }
}

fn extract_spec_attn_dims(spec: &ModelSpec) -> (usize, usize, usize, usize, usize) {
    let tuple = |qh, kvh, qk, v| (qh, kvh, qk, qk, v);
    match spec.attn_cfgs.first() {
        Some(AttentionSpec::Gqa(g)) => {
            tuple(g.q_heads.get(), g.kv_heads.get(), g.head_dim, g.head_dim)
        }
        Some(AttentionSpec::Mla(m)) => tuple(
            m.num_heads.get(),
            1,
            m.qk_nope_head_dim + m.qk_rope_head_dim,
            m.v_head_dim,
        ),
        Some(AttentionSpec::Kda(k)) => {
            tuple(k.num_heads.get(), k.num_heads.get(), k.head_dim, k.head_dim)
        }
        Some(AttentionSpec::Mamba2(m)) => {
            tuple(m.num_heads.get(), m.num_heads.get(), m.head_dim, m.head_dim)
        }
        Some(AttentionSpec::Rwkv7(r)) => {
            tuple(r.num_heads.get(), r.num_heads.get(), r.head_dim, r.head_dim)
        }
        None => tuple(
            DEFAULT_SPEC_FALLBACK_HEADS,
            DEFAULT_SPEC_FALLBACK_HEADS,
            DEFAULT_SPEC_FALLBACK_HEAD_DIM,
            DEFAULT_SPEC_FALLBACK_HEAD_DIM,
        ),
    }
}

struct SpecMlpExtractedDims {
    intermediate_size: usize,
    moe_intermediate_size: usize,
    shared_intermediate_size: usize,
    num_experts: usize,
    num_experts_per_tok: usize,
    n_group: usize,
    topk_group: usize,
    routed_scaling_factor: f64,
    norm_topk_prob: bool,
    score_function: String,
    first_k_dense_replace: usize,
}

fn extract_spec_mlp_dims(spec: &ModelSpec) -> SpecMlpExtractedDims {
    let mut intermediate_size = spec.dims.hidden_size * 4;
    let mut moe_intermediate_size = 0;
    let mut shared_intermediate_size = 0;
    let mut num_experts = 0;
    let mut num_experts_per_tok = 0;
    let mut n_group = 1;
    let mut topk_group = 1;
    let mut routed_scaling_factor = 1.0;
    let mut norm_topk_prob = false;
    let mut score_function = SCORE_SIGMOID.to_owned();

    for mlp in &spec.mlp_cfgs {
        match mlp {
            MlpSpec::Dense(d) => {
                intermediate_size = d.intermediate;
            }
            MlpSpec::Moe(m) => {
                moe_intermediate_size = m.intermediate;
                shared_intermediate_size = m.shared.as_ref().map_or(0, |s| s.intermediate);
                num_experts = m.n_routed.get();
                num_experts_per_tok = m.top_k.get();
                match &m.routing {
                    RoutingSpec::SigmoidGroupTopK(s) => {
                        n_group = s.n_group;
                        topk_group = s.topk_group;
                        routed_scaling_factor = f64::from(s.scaling);
                        norm_topk_prob = s.norm_topk;
                        SCORE_SIGMOID.clone_into(&mut score_function);
                    }
                    RoutingSpec::SoftmaxTopK(s) => {
                        n_group = 1;
                        topk_group = 1;
                        routed_scaling_factor = 1.0;
                        norm_topk_prob = s.norm_topk;
                        SCORE_SOFTMAX.clone_into(&mut score_function);
                    }
                    RoutingSpec::SigmoidTopK(s) => {
                        n_group = 1;
                        topk_group = 1;
                        routed_scaling_factor = 1.0;
                        norm_topk_prob = s.norm_topk;
                        SCORE_SIGMOID.clone_into(&mut score_function);
                    }
                }
            }
        }
    }

    let first_k_dense_replace = spec
        .layers
        .iter()
        .take_while(|p| p.mlp == MlpKind::Dense)
        .count();

    SpecMlpExtractedDims {
        intermediate_size,
        moe_intermediate_size,
        shared_intermediate_size,
        num_experts,
        num_experts_per_tok,
        n_group,
        topk_group,
        routed_scaling_factor,
        norm_topk_prob,
        score_function,
        first_k_dense_replace,
    }
}

impl From<&BailingConfig> for ModelSpec {
    fn from(c: &BailingConfig) -> Self {
        c.to_spec()
    }
}

impl From<BailingConfig> for ModelSpec {
    fn from(c: BailingConfig) -> Self {
        c.to_spec()
    }
}

//! Decoder layer, attention/MLP module enums, and Gemma-4 extension descriptors.

use flm_common::{LayerIdx, LayerPlan};

use crate::{
    ModelConfig,
    modules::{
        dense_mlp::DenseMlp,
        gqa::GqaAttention,
        kda::KdaAttention,
        linear::QuantLinear,
        mla::MlaAttention,
        moe::MoeBlock,
        norm::RmsNorm,
        prerouter::PrerouterHead,
        recurrent::{Mamba2LayerWeights, RecurrentLayerState, Rwkv7LayerWeights},
    },
};

/// Attention module choice per layer plan (GQA vs MLA vs KDA vs Mamba-2 vs RWKV-7).
#[derive(Debug, Clone)]
pub enum AttentionModule {
    /// Grouped-Query Attention (MHA/GQA/MQA).
    Gqa(GqaAttention),
    /// Multi-Head Latent Attention with compressed KV cache.
    Mla(MlaAttention),
    /// Kimi Delta Attention with recurrent state.
    Kda(KdaAttention),
    /// `Mamba-2` State Space Duality (`SSD`) recurrent layer (`L179.C`).
    Mamba2(Box<Mamba2LayerWeights>),
    /// `RWKV-7` generalized delta-rule WKV + token-shift recurrent layer (`L179.C`).
    Rwkv7(Box<Rwkv7LayerWeights>),
}

impl AttentionModule {
    /// Returns `true` if any projection has an active `LoRA` delta adapter.
    #[must_use]
    pub const fn has_active_lora(&self) -> bool {
        match self {
            Self::Gqa(gqa) => gqa.has_active_lora(),
            Self::Mla(mla) => mla.has_active_lora(),
            Self::Kda(kda) => kda.has_active_lora(),
            Self::Mamba2(_) | Self::Rwkv7(_) => false,
        }
    }

    /// Return the total resident weight byte footprint of this attention module (`L162.C.1`).
    #[must_use]
    pub fn resident_weight_bytes(&self) -> usize {
        let f32_bytes = size_of::<f32>();
        match self {
            Self::Gqa(gqa) => {
                gqa.q_proj.resident_weight_bytes()
                    + gqa.k_proj.resident_weight_bytes()
                    + gqa.v_proj.resident_weight_bytes()
                    + gqa.o_proj.resident_weight_bytes()
                    + gqa
                        .q_norm
                        .as_ref()
                        .map_or(0, |n| n.weight.len() * f32_bytes)
                    + gqa
                        .k_norm
                        .as_ref()
                        .map_or(0, |n| n.weight.len() * f32_bytes)
                    + gqa.q_bias.as_ref().map_or(0, |b| b.len() * f32_bytes)
                    + gqa.k_bias.as_ref().map_or(0, |b| b.len() * f32_bytes)
                    + gqa.v_bias.as_ref().map_or(0, |b| b.len() * f32_bytes)
            }
            Self::Mla(mla) => {
                mla.q_a_proj.resident_weight_bytes()
                    + mla.q_a_layernorm.resident_weight_bytes()
                    + mla.q_b_proj.resident_weight_bytes()
                    + mla.kv_a_proj_with_mqa.resident_weight_bytes()
                    + mla.kv_a_layernorm.resident_weight_bytes()
                    + mla.kv_b_proj.resident_weight_bytes()
                    + mla
                        .g_proj
                        .as_ref()
                        .map_or(0, QuantLinear::resident_weight_bytes)
                    + mla.dense.resident_weight_bytes()
            }
            Self::Kda(kda) => {
                kda.q_proj.resident_weight_bytes()
                    + kda.k_proj.resident_weight_bytes()
                    + kda.v_proj.resident_weight_bytes()
                    + kda.f_proj.resident_weight_bytes()
                    + kda.b_proj.resident_weight_bytes()
                    + kda.g_proj.resident_weight_bytes()
                    + kda.o_proj.resident_weight_bytes()
                    + (kda.q_conv_weight.len()
                        + kda.k_conv_weight.len()
                        + kda.v_conv_weight.len()
                        + kda.a_log.len()
                        + kda.dt_bias.len()
                        + kda.o_norm.weight.len())
                        * f32_bytes
            }
            Self::Mamba2(m) => {
                (m.in_proj.len()
                    + m.conv1d.len()
                    + m.dt_proj.len()
                    + m.dt_bias.len()
                    + m.a_log.len()
                    + m.d_skip.len()
                    + m.out_proj.len())
                    * f32_bytes
            }
            Self::Rwkv7(r) => {
                (r.time_decay.len()
                    + r.time_first.len()
                    + r.time_mix.len()
                    + r.r_proj.len()
                    + r.k_proj.len()
                    + r.v_proj.len()
                    + r.o_proj.len()
                    + r.channel_mix_k.len()
                    + r.cm_key_proj.len()
                    + r.cm_value_proj.len()
                    + r.cm_receptance_proj.as_ref().map_or(0, Vec::len))
                    * f32_bytes
            }
        }
    }
}

/// MLP module choice per layer plan (Dense vs `MoE`).
#[derive(Debug, Clone)]
pub enum MlpModule {
    /// Layer 0 Dense `SwiGLU` MLP.
    Dense(Box<DenseMlp>),
    /// Layers 1..23 Mixture of Experts with ungated shared expert.
    Moe(MoeBlock),
}

impl MlpModule {
    /// Returns `true` if any projection has an active `LoRA` delta adapter.
    #[must_use]
    pub fn has_active_lora(&self) -> bool {
        match self {
            Self::Dense(dense) => dense.has_active_lora(),
            Self::Moe(moe) => moe.has_active_lora(),
        }
    }

    /// Return the total resident weight byte footprint of this MLP module (`L162.C.1`).
    #[must_use]
    pub fn resident_weight_bytes(&self) -> usize {
        self.non_routed_weight_bytes() + self.routed_expert_weight_bytes()
    }

    /// Weight bytes read by every token: the dense MLP, or the `MoE` router and shared expert
    /// (`L164.E.1`).
    #[must_use]
    pub fn non_routed_weight_bytes(&self) -> usize {
        match self {
            Self::Dense(dense) => {
                dense.gate_proj.resident_weight_bytes()
                    + dense.up_proj.resident_weight_bytes()
                    + dense.down_proj.resident_weight_bytes()
            }
            Self::Moe(moe) => {
                (moe.gate_weight.len() + moe.expert_bias.len()) * size_of::<f32>()
                    + moe.shared_up_proj.resident_weight_bytes()
                    + moe.shared_gate_proj.resident_weight_bytes()
                    + moe.shared_down_proj.resident_weight_bytes()
            }
        }
    }

    /// Host-resident bytes of all routed expert bundles (`0` for a dense MLP).
    #[must_use]
    pub fn routed_expert_weight_bytes(&self) -> usize {
        match self {
            Self::Dense(_) => 0,
            Self::Moe(moe) => moe
                .experts
                .iter()
                .map(|e| {
                    e.up_proj.resident_weight_bytes()
                        + e.gate_proj.resident_weight_bytes()
                        + e.down_proj.resident_weight_bytes()
                })
                .sum::<usize>(),
        }
    }
}

/// Minimal head count used when constructing an inactive placeholder attention module.
const INACTIVE_PLACEHOLDER_HEADS: usize = 1;
/// Minimal even head dimension used when constructing an inactive placeholder attention module.
const INACTIVE_PLACEHOLDER_HEAD_DIM: usize = 2;
/// Fallback `RoPE` base frequency for an inactive placeholder attention module.
const INACTIVE_PLACEHOLDER_ROPE_THETA: f64 = 10_000.0;
/// Minimum valid `RoPE` base frequency strictly above `1.0`.
const MIN_VALID_ROPE_THETA: f64 = 1.0;

#[must_use]
fn resolve_placeholder_rms_eps(rms_norm_eps: f64) -> f32 {
    if rms_norm_eps > 0.0 {
        let converted = flm_common::sampling::f64_to_f32_lossy(
            rms_norm_eps,
            crate::constants::RMS_NORM_EPS_DEFAULT,
        );
        if converted > 0.0 {
            return converted;
        }
    }
    crate::constants::RMS_NORM_EPS_DEFAULT
}

#[must_use]
fn build_inactive_attention(plan: &LayerPlan, rope_theta: f64, eps: f32) -> AttentionModule {
    let gs = crate::constants::QUANT_GROUP_SIZE;
    let zero_linear = || QuantLinear::zeros_with_group_size(0, 0, gs);
    let zero_norm = || RmsNorm::empty_placeholder(eps);
    match plan.attention {
        flm_common::AttentionKind::Gqa => AttentionModule::Gqa(GqaAttention::new(
            crate::modules::gqa::GqaConfig {
                num_heads: INACTIVE_PLACEHOLDER_HEADS,
                num_kv_heads: INACTIVE_PLACEHOLDER_HEADS,
                head_dim: INACTIVE_PLACEHOLDER_HEAD_DIM,
                softcap: 0.0,
                sliding_window: 0,
                rope_theta,
                rope_style: flm_common::spec::RopeStyle::Neox,
                attn_output_gate: false,
                partial_rotary_factor: flm_common::spec::FULL_ROTARY_FACTOR,
            },
            crate::modules::gqa::GqaProjections {
                q_proj: zero_linear(),
                k_proj: zero_linear(),
                v_proj: zero_linear(),
                o_proj: zero_linear(),
                q_norm: None,
                k_norm: None,
            },
        )),
        flm_common::AttentionKind::Mla => AttentionModule::Mla(MlaAttention::from_spec(
            crate::modules::mla::MlaProjections {
                q_a_proj: zero_linear(),
                q_a_layernorm: zero_norm(),
                q_b_proj: zero_linear(),
                kv_a_proj_with_mqa: zero_linear(),
                kv_a_layernorm: zero_norm(),
                kv_b_proj: zero_linear(),
                g_proj: None,
                dense: zero_linear(),
            },
            &flm_common::MlaSpec {
                num_heads: flm_common::HeadCount::new(INACTIVE_PLACEHOLDER_HEADS),
                q_lora_rank: INACTIVE_PLACEHOLDER_HEADS,
                kv_lora_rank: INACTIVE_PLACEHOLDER_HEADS,
                qk_nope_head_dim: INACTIVE_PLACEHOLDER_HEAD_DIM,
                qk_rope_head_dim: INACTIVE_PLACEHOLDER_HEAD_DIM,
                v_head_dim: INACTIVE_PLACEHOLDER_HEAD_DIM,
            },
            rope_theta,
        )),
        flm_common::AttentionKind::Kda => AttentionModule::Kda(KdaAttention::new(
            crate::modules::kda::KdaProjections {
                q_proj: zero_linear(),
                k_proj: zero_linear(),
                v_proj: zero_linear(),
                f_proj: zero_linear(),
                b_proj: zero_linear(),
                g_proj: zero_linear(),
                o_proj: zero_linear(),
            },
            crate::modules::kda::KdaCpuWeights {
                q_conv_weight: Vec::new(),
                k_conv_weight: Vec::new(),
                v_conv_weight: Vec::new(),
                a_log: Vec::new(),
                dt_bias: Vec::new(),
                o_norm: zero_norm(),
            },
        )),
        flm_common::AttentionKind::Mamba2 => {
            AttentionModule::Mamba2(Box::new(Mamba2LayerWeights {
                num_heads: INACTIVE_PLACEHOLDER_HEADS,
                head_dim: INACTIVE_PLACEHOLDER_HEAD_DIM,
                d_state: INACTIVE_PLACEHOLDER_HEADS,
                conv_kernel: INACTIVE_PLACEHOLDER_HEAD_DIM,
                in_proj: Vec::new(),
                conv1d: Vec::new(),
                dt_proj: Vec::new(),
                dt_bias: Vec::new(),
                a_log: Vec::new(),
                d_skip: Vec::new(),
                out_proj: Vec::new(),
            }))
        }
        flm_common::AttentionKind::Rwkv7 => AttentionModule::Rwkv7(Box::new(Rwkv7LayerWeights {
            num_heads: INACTIVE_PLACEHOLDER_HEADS,
            head_dim: INACTIVE_PLACEHOLDER_HEAD_DIM,
            cm_intermediate: INACTIVE_PLACEHOLDER_HEAD_DIM,
            time_decay: Vec::new(),
            time_first: Vec::new(),
            time_mix: Vec::new(),
            r_proj: Vec::new(),
            k_proj: Vec::new(),
            v_proj: Vec::new(),
            o_proj: Vec::new(),
            channel_mix_k: Vec::new(),
            cm_key_proj: Vec::new(),
            cm_value_proj: Vec::new(),
            cm_receptance_proj: None,
        })),
    }
}

/// Preallocated per-token scratch slices borrowed from [`super::ModelState`] for zero-allocation
/// single-token [`DecoderLayer`] evaluation (`L179.C`).
#[derive(Debug)]
pub struct LayerTokenScratch<'a> {
    /// Pre-attention `RMSNorm` output (`[hidden_size]`).
    pub h_norm: &'a mut [f32],
    /// Attention or recurrent sub-layer output (`[hidden_size]`).
    pub h_attn: &'a mut [f32],
    /// Post-attention `RMSNorm` output (`[hidden_size]`).
    pub m_in: &'a mut [f32],
    /// Feed-forward (`Dense` or `MoE`) sub-layer output (`[hidden_size]`).
    pub h_mlp: &'a mut [f32],
}

fn validate_layer_token_scratch(
    hidden: usize,
    h: &[f32],
    scratch: &LayerTokenScratch<'_>,
    caller: &'static str,
) -> flm_common::Result<()> {
    if h.len() != hidden
        || scratch.h_norm.len() != hidden
        || scratch.h_attn.len() != hidden
        || scratch.m_in.len() != hidden
        || scratch.h_mlp.len() != hidden
    {
        return Err(flm_common::Error::InvalidShape(format!(
            "{caller} expected dim {hidden}, got h={} h_norm={} h_attn={} m_in={} h_mlp={}",
            h.len(),
            scratch.h_norm.len(),
            scratch.h_attn.len(),
            scratch.m_in.len(),
            scratch.h_mlp.len(),
        )));
    }
    Ok(())
}

/// A complete transformer decoder layer.
#[derive(Debug, Clone)]
pub struct DecoderLayer {
    /// Zero-based layer index.
    pub layer_idx: LayerIdx,
    /// Static execution plan for this layer.
    pub plan: LayerPlan,
    /// Pre-attention `RMSNorm` (or low-rank `GatedNorm`).
    pub input_layernorm: RmsNorm,
    /// Attention mechanism (MLA, KDA, GQA, Mamba-2, or RWKV-7).
    pub attention: AttentionModule,
    /// Optional post-self-attention norm applied to attention output before residual add (`GigaChat-4` `pre_post`).
    pub post_self_attn_layernorm: Option<RmsNorm>,
    /// Post-attention / pre-MLP `RMSNorm` (or low-rank `GatedNorm`).
    pub post_attention_layernorm: RmsNorm,
    /// MLP block (Dense or `MoE`).
    pub mlp: MlpModule,
    /// Optional post-feedforward norm applied to MLP output before residual add (`GigaChat-4` `pre_post`).
    pub post_feedforward_layernorm: Option<RmsNorm>,
    /// Optional trained prerouter head.
    pub prerouter: Option<PrerouterHead>,
}

impl DecoderLayer {
    /// Construct a zero-weight placeholder for a layer masked out by [`crate::loader::ActiveLayerMask`] (`L162.C.1`).
    #[must_use]
    pub fn inactive_placeholder(plan: &LayerPlan, config: &ModelConfig) -> Self {
        let gs = crate::constants::QUANT_GROUP_SIZE;
        let eps = resolve_placeholder_rms_eps(config.rms_norm_eps);
        let zero_linear = || QuantLinear::zeros_with_group_size(0, 0, gs);
        let zero_norm = || RmsNorm::empty_placeholder(eps);
        let rope_theta =
            if config.rope_theta.is_finite() && config.rope_theta > MIN_VALID_ROPE_THETA {
                config.rope_theta
            } else {
                INACTIVE_PLACEHOLDER_ROPE_THETA
            };
        let attention = build_inactive_attention(plan, rope_theta, eps);
        Self {
            layer_idx: plan.layer_idx,
            plan: *plan,
            input_layernorm: zero_norm(),
            attention,
            post_self_attn_layernorm: None,
            post_attention_layernorm: zero_norm(),
            mlp: MlpModule::Dense(Box::new(DenseMlp::new(
                zero_linear(),
                zero_linear(),
                zero_linear(),
            ))),
            post_feedforward_layernorm: None,
            prerouter: None,
        }
    }

    /// Returns `true` when this decoder layer holds active resident weights (`L162.C.1`).
    #[must_use]
    pub const fn is_active(&self) -> bool {
        self.input_layernorm.dim > 0
    }

    /// Returns `true` if this layer uses any `pre_post` sandwich norm or low-rank `GatedNorm`.
    #[must_use]
    pub const fn has_sandwich_or_gated_norms(&self) -> bool {
        self.input_layernorm.has_lowrank_gate()
            || self.post_attention_layernorm.has_lowrank_gate()
            || self.post_self_attn_layernorm.is_some()
            || self.post_feedforward_layernorm.is_some()
    }

    /// Apply optional `post_self_attn_layernorm` in-place across `[num_tokens, hidden_size]`.
    pub fn apply_post_self_attn_norm_batch_inplace(&self, h_attn: &mut [f32], num_tokens: usize) {
        if let Some(ref norm) = self.post_self_attn_layernorm {
            norm.forward_batch_inplace(h_attn, num_tokens);
        }
    }

    /// Apply optional `post_feedforward_layernorm` in-place across `[num_tokens, hidden_size]`.
    pub fn apply_post_feedforward_norm_batch_inplace(&self, h_mlp: &mut [f32], num_tokens: usize) {
        if let Some(ref norm) = self.post_feedforward_layernorm {
            norm.forward_batch_inplace(h_mlp, num_tokens);
        }
    }

    /// Return the total resident weight byte footprint of this decoder layer (`0` when inactive).
    #[must_use]
    pub fn resident_weight_bytes(&self) -> usize {
        if !self.is_active() {
            return 0;
        }
        self.non_routed_weight_bytes() + self.mlp.routed_expert_weight_bytes()
    }

    /// Weight bytes this layer reads for every token: norms, attention and the non-routed MLP
    /// (`0` when inactive, `L164.E.1`). Routed experts are excluded; each token reads only its
    /// own top-k bundles.
    #[must_use]
    pub fn non_routed_weight_bytes(&self) -> usize {
        if !self.is_active() {
            return 0;
        }
        self.input_layernorm.resident_weight_bytes()
            + self
                .post_self_attn_layernorm
                .as_ref()
                .map_or(0, RmsNorm::resident_weight_bytes)
            + self.post_attention_layernorm.resident_weight_bytes()
            + self
                .post_feedforward_layernorm
                .as_ref()
                .map_or(0, RmsNorm::resident_weight_bytes)
            + self.attention.resident_weight_bytes()
            + self.mlp.non_routed_weight_bytes()
    }

    /// Returns `true` if attention or MLP has an active `LoRA` delta adapter.
    #[must_use]
    pub fn has_active_lora(&self) -> bool {
        self.attention.has_active_lora() || self.mlp.has_active_lora()
    }

    /// Execute one token through this decoder layer in-place on `h` using preallocated [`LayerTokenScratch`]
    /// with zero per-token heap allocations (`L179.C`, Gate 6).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if `h` or `scratch` dimensions mismatch `input_layernorm.dim`
    /// or if `state` disagrees with `self.attention`.
    pub fn forward_token(
        &self,
        h: &mut [f32],
        state: &mut super::LayerState,
        residual_multiplier: Option<f32>,
        scratch: &mut LayerTokenScratch<'_>,
    ) -> flm_common::Result<()> {
        const CALLER: &str = "DecoderLayer::forward_token";
        validate_layer_token_scratch(self.input_layernorm.dim, h, scratch, CALLER)?;
        self.input_layernorm.forward(h, scratch.h_norm);
        match (&self.attention, state) {
            (AttentionModule::Gqa(gqa), super::LayerState::Gqa(cache)) => {
                let pos = cache.len();
                gqa.try_forward(scratch.h_norm, pos, cache, scratch.h_attn)?;
            }
            (AttentionModule::Mla(mla), super::LayerState::Mla(cache)) => {
                let pos = cache.len();
                mla.forward(scratch.h_norm, pos, cache, scratch.h_attn);
            }
            (
                AttentionModule::Kda(kda),
                super::LayerState::Kda {
                    conv_q,
                    conv_k,
                    conv_v,
                    ssm,
                },
            ) => {
                kda.forward(scratch.h_norm, conv_q, conv_k, conv_v, ssm, scratch.h_attn);
            }
            (AttentionModule::Mamba2(weights), super::LayerState::Mamba2(mamba)) => {
                mamba.ensure_layer_weights(weights);
                RecurrentLayerState::step_token(mamba.as_mut(), scratch.h_norm, scratch.h_attn)?;
            }
            (AttentionModule::Rwkv7(weights), super::LayerState::Rwkv7(rwkv)) => {
                rwkv.ensure_layer_weights(weights);
                RecurrentLayerState::step_token(rwkv.as_mut(), scratch.h_norm, scratch.h_attn)?;
            }
            _ => {
                return Err(flm_common::Error::Config(format!(
                    "layer {}: attention module and execution state disagree",
                    self.layer_idx.get()
                )));
            }
        }
        self.finish_token_mlp_inplace(h, residual_multiplier, scratch)
    }

    /// Execute one token through a recurrent (`Mamba2` or `Rwkv7`) decoder layer in-place on `h`
    /// using GPU `step_token_gpu` and preallocated [`LayerTokenScratch`] with zero per-token
    /// residual/norm heap allocations (`L179.C`, Gate 6).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if dimensions mismatch, `state` disagrees with `self.attention`, or GPU dispatch fails.
    pub fn forward_token_gpu(
        &self,
        registry: &flm_ops::registry::KernelRegistry,
        h: &mut [f32],
        state: &mut super::LayerState,
        residual_multiplier: Option<f32>,
        scratch: &mut LayerTokenScratch<'_>,
    ) -> flm_common::Result<()> {
        const CALLER: &str = "DecoderLayer::forward_token_gpu";
        validate_layer_token_scratch(self.input_layernorm.dim, h, scratch, CALLER)?;
        self.input_layernorm.forward(h, scratch.h_norm);
        match (&self.attention, state) {
            (AttentionModule::Mamba2(weights), super::LayerState::Mamba2(mamba)) => {
                mamba.ensure_layer_weights(weights);
                mamba.step_token_gpu(registry, scratch.h_norm, scratch.h_attn)?;
            }
            (AttentionModule::Rwkv7(weights), super::LayerState::Rwkv7(rwkv)) => {
                rwkv.ensure_layer_weights(weights);
                rwkv.step_token_gpu(registry, scratch.h_norm, scratch.h_attn)?;
            }
            _ => {
                return Err(flm_common::Error::Config(format!(
                    "layer {}: forward_token_gpu requires Mamba2 or Rwkv7 recurrent layer and matching state",
                    self.layer_idx.get()
                )));
            }
        }
        self.finish_token_mlp_inplace(h, residual_multiplier, scratch)
    }

    fn finish_token_mlp_inplace(
        &self,
        h: &mut [f32],
        residual_multiplier: Option<f32>,
        scratch: &mut LayerTokenScratch<'_>,
    ) -> flm_common::Result<()> {
        if let Some(ref post_self_attn) = self.post_self_attn_layernorm {
            post_self_attn.forward_inplace(scratch.h_attn);
        }
        if let Some(res_mult) = residual_multiplier {
            for (hv, &av) in h.iter_mut().zip(scratch.h_attn.iter()) {
                *hv += av * res_mult;
            }
            self.post_attention_layernorm.forward(h, scratch.m_in);
        } else if self.post_attention_layernorm.has_lowrank_gate() {
            for (hv, &av) in h.iter_mut().zip(scratch.h_attn.iter()) {
                *hv += av;
            }
            self.post_attention_layernorm.forward(h, scratch.m_in);
        } else {
            flm_ops::kernels::attention_gqa_decode::parallel_add_rmsnorm_cpu(
                h,
                scratch.h_attn,
                None,
                &self.post_attention_layernorm.weight,
                self.post_attention_layernorm.eps,
                scratch.m_in,
            );
        }
        match &self.mlp {
            MlpModule::Dense(dense) => {
                dense.try_forward_batch(scratch.m_in, 1, scratch.h_mlp)?;
            }
            MlpModule::Moe(moe) => {
                moe.forward_batch(scratch.m_in, 1, scratch.h_mlp);
            }
        }
        if let Some(ref post_ffn) = self.post_feedforward_layernorm {
            post_ffn.forward_inplace(scratch.h_mlp);
        }
        if let Some(res_mult) = residual_multiplier {
            for (hv, &mv) in h.iter_mut().zip(scratch.h_mlp.iter()) {
                *hv += mv * res_mult;
            }
        } else {
            for (hv, &mv) in h.iter_mut().zip(scratch.h_mlp.iter()) {
                *hv += mv;
            }
        }
        Ok(())
    }
}

/// Alias for [`LayerTokenScratch`] retained for single-token layer drivers (`L179.C`, Gate 6).
pub type TokenLayerScratch<'a> = LayerTokenScratch<'a>;

/// Per-layer input (PLE) embedding and projection module for Gemma 4 (`hidden_size_per_layer_input`).
#[derive(Debug, Clone)]
pub struct Gemma4PerLayerInput {
    /// Per-layer input dimension (`256` for Gemma 4 E4B).
    pub ple_dim: usize,
    /// Number of decoder layers (`42` for Gemma 4 E4B).
    pub num_layers: usize,
    /// Token-indexed per-layer embedding table (`[vocab_size, num_layers * ple_dim]`).
    pub embed_tokens_per_layer: QuantLinear,
    /// Model-level projection from scaled hidden state (`[num_layers * ple_dim, hidden_size]`).
    pub per_layer_model_projection: QuantLinear,
    /// `RMSNorm` over each layer's `ple_dim` slice (`[ple_dim]`).
    pub per_layer_projection_norm: RmsNorm,
}

/// Per-layer Gemma 4 E4B architectural extensions (`pre_feedforward_layernorm`, `post_feedforward_layernorm`, KV-sharing, PLE gate/proj, `layer_scalar`).
#[derive(Debug, Clone)]
pub struct Gemma4LayerExt {
    /// Pre-feedforward `RMSNorm` applied after attention residual addition (`[hidden_size]`).
    pub pre_feedforward_layernorm: RmsNorm,
    /// Post-feedforward `RMSNorm` applied to MLP output before residual addition (`[hidden_size]`).
    pub post_feedforward_layernorm: RmsNorm,
    /// Source layer index `< layer_idx` when this layer shares an earlier layer's KV cache (`layers 24..41`).
    pub kv_shared_from: Option<usize>,
    /// Per-layer input gate (`[ple_dim, hidden_size]`).
    pub per_layer_input_gate: Option<QuantLinear>,
    /// Per-layer input projection (`[hidden_size, ple_dim]`).
    pub per_layer_projection: Option<QuantLinear>,
    /// Post-per-layer-input `RMSNorm` (`[hidden_size]`).
    pub post_per_layer_input_norm: Option<RmsNorm>,
    /// Per-layer output multiplier (`layer_scalar`).
    pub layer_scalar: Option<f32>,
}

/// Model-level Gemma 4 E4B architectural extensions.
#[derive(Debug, Clone)]
pub struct Gemma4ModelExt {
    /// Input embedding multiplier (`sqrt(hidden_size)`).
    pub embed_scale: f32,
    /// Final logit tanh softcapping bound (`30.0`).
    pub final_logit_softcap: Option<f32>,
    /// Optional per-layer input (PLE) tables and projection.
    pub per_layer_embed: Option<Gemma4PerLayerInput>,
    /// Per-layer extensions indexed by `layer_idx`.
    pub layers: Vec<Gemma4LayerExt>,
}

#[cfg(test)]
mod tests {
    use flm_common::{AttentionKind, CfgIdx, LayerIdx, LayerPlan, MlpKind};
    use flm_testkit::TinyModelSpec;

    use super::DecoderLayer;
    use crate::{ModelConfig, constants::RMS_NORM_EPS_DEFAULT};

    const SUB_NANOSECOND_EPS_F64: f64 = 1e-12;
    const SUB_NANOSECOND_EPS_F32: f32 = 1e-12;

    #[test]
    fn inactive_placeholder_preserves_sub_nanosecond_rms_norm_eps() -> flm_common::Result<()> {
        let mut cfg = ModelConfig::from_json_str(&TinyModelSpec::default().config_json_string())?;
        let plan = LayerPlan {
            layer_idx: LayerIdx::new(0),
            attention: AttentionKind::Gqa,
            attn_cfg: CfgIdx::new(0),
            mlp: MlpKind::Dense,
            mlp_cfg: CfgIdx::new(0),
        };

        cfg.rms_norm_eps = SUB_NANOSECOND_EPS_F64;
        let layer = DecoderLayer::inactive_placeholder(&plan, &cfg);
        assert_eq!(
            layer.input_layernorm.eps.to_bits(),
            SUB_NANOSECOND_EPS_F32.to_bits()
        );
        assert!(!layer.is_active());

        for invalid in [0.0, -1e-6, f64::NAN, f64::INFINITY] {
            cfg.rms_norm_eps = invalid;
            let fallback_layer = DecoderLayer::inactive_placeholder(&plan, &cfg);
            assert_eq!(
                fallback_layer.input_layernorm.eps.to_bits(),
                RMS_NORM_EPS_DEFAULT.to_bits()
            );
        }
        Ok(())
    }
}

//! Dummy model generation for testing, microbenchmarking, and graph verification without real checkpoint weights.

use std::sync::Arc;

use flm_common::{AttentionKind, LayerPlan, MlpKind, RopeStyle};
use gpu_compute::ComputeDevice;

use crate::{
    ModelConfig,
    constants::{
        KDA_HEAD_DIM, MLA_KV_LORA_RANK, MLA_LATENT_CACHE_DIM, MLA_Q_LORA_RANK, MLA_QK_HEAD_DIM,
        MLA_QK_NOPE_HEAD_DIM, MLA_V_HEAD_DIM, NUM_ATTENTION_HEADS, QUANT_GROUP_SIZE,
    },
    model::{AttentionModule, DecoderLayer, MlpModule, Model},
    modules::{
        dense_mlp::DenseMlp,
        gqa::{GqaAttention, GqaConfig, GqaProjections},
        kda::{KdaAttention, KdaCpuWeights, KdaProjections},
        linear::{QuantBuffer, QuantLinear},
        mla::{MlaAttention, MlaProjections},
        moe::{ExpertBundle, MoeBlock},
        norm::RmsNorm,
    },
};

fn dummy_mla(hidden: usize, quant_gs: usize, rope_theta: f64) -> AttentionModule {
    AttentionModule::Mla(MlaAttention::from_spec(
        MlaProjections {
            q_a_proj: QuantLinear::zeros_with_group_size(hidden, MLA_Q_LORA_RANK, quant_gs),
            q_a_layernorm: RmsNorm::unity(MLA_Q_LORA_RANK),
            q_b_proj: QuantLinear::zeros_with_group_size(
                MLA_Q_LORA_RANK,
                NUM_ATTENTION_HEADS * MLA_QK_HEAD_DIM,
                quant_gs,
            ),
            kv_a_proj_with_mqa: QuantLinear::zeros_with_group_size(
                hidden,
                MLA_LATENT_CACHE_DIM,
                quant_gs,
            ),
            kv_a_layernorm: RmsNorm::unity(MLA_KV_LORA_RANK),
            kv_b_proj: QuantLinear::zeros_with_group_size(
                MLA_KV_LORA_RANK,
                NUM_ATTENTION_HEADS * (MLA_QK_NOPE_HEAD_DIM + MLA_V_HEAD_DIM),
                quant_gs,
            ),
            g_proj: Some(QuantLinear::zeros_with_group_size(
                hidden,
                NUM_ATTENTION_HEADS,
                quant_gs,
            )),
            dense: QuantLinear::zeros_with_group_size(
                NUM_ATTENTION_HEADS * MLA_V_HEAD_DIM,
                hidden,
                quant_gs,
            ),
        },
        &flm_common::MlaSpec {
            q_lora_rank: MLA_Q_LORA_RANK,
            kv_lora_rank: MLA_KV_LORA_RANK,
            qk_nope_head_dim: MLA_QK_NOPE_HEAD_DIM,
            qk_rope_head_dim: (MLA_LATENT_CACHE_DIM - MLA_KV_LORA_RANK),
            v_head_dim: MLA_V_HEAD_DIM,
            num_heads: flm_common::HeadCount(NUM_ATTENTION_HEADS),
        },
        rope_theta,
    ))
}

fn dummy_gqa(
    plan: &LayerPlan,
    config: &ModelConfig,
    hidden: usize,
    quant_gs: usize,
) -> AttentionModule {
    let spec = config.to_spec();
    let default_head_dim = if hidden >= 2048 { 128 } else { 64 };
    let default_num_heads = hidden.div_euclid(default_head_dim).max(1);
    let (mut gqa_cfg, has_qk_norm) = if let Some(flm_common::AttentionSpec::Gqa(gqa)) =
        spec.attn_cfgs.get(plan.attn_cfg.get())
        && gqa.q_heads.get() > 0
        && gqa.kv_heads.get() > 0
        && gqa.head_dim > 0
    {
        (
            GqaConfig {
                num_heads: gqa.q_heads.get(),
                num_kv_heads: gqa.kv_heads.get(),
                head_dim: gqa.head_dim,
                softcap: gqa.logit_softcap.unwrap_or(0.0),
                sliding_window: gqa.sliding_window.map_or(0, flm_common::WindowSize::get),
                rope_theta: spec.rope.theta,
                rope_style: spec.rope.style,
                attn_output_gate: gqa.attn_output_gate,
                partial_rotary_factor: spec.rope.partial_rotary_factor,
            },
            gqa.qk_norm.is_some(),
        )
    } else {
        (
            GqaConfig {
                num_heads: default_num_heads,
                num_kv_heads: default_num_heads,
                head_dim: default_head_dim,
                softcap: 0.0,
                sliding_window: 0,
                rope_theta: 10000.0,
                rope_style: RopeStyle::Neox,
                attn_output_gate: false,
                partial_rotary_factor: 1.0,
            },
            false,
        )
    };
    if gqa_cfg.validate().is_err() {
        gqa_cfg.partial_rotary_factor = 1.0;
    }
    let q_dim = gqa_cfg.num_heads * gqa_cfg.head_dim;
    let q_proj_out = if gqa_cfg.attn_output_gate {
        q_dim * 2
    } else {
        q_dim
    };
    let kv_dim = gqa_cfg.num_kv_heads * gqa_cfg.head_dim;
    let o_quant_gs = quant_gs.min(q_dim.max(1));
    AttentionModule::Gqa(GqaAttention::new(
        gqa_cfg,
        GqaProjections {
            q_proj: QuantLinear::zeros_with_group_size(hidden, q_proj_out, quant_gs),
            k_proj: QuantLinear::zeros_with_group_size(hidden, kv_dim, quant_gs),
            v_proj: QuantLinear::zeros_with_group_size(hidden, kv_dim, quant_gs),
            o_proj: QuantLinear::zeros_with_group_size(q_dim, hidden, o_quant_gs),
            q_norm: has_qk_norm.then(|| RmsNorm::unity(gqa_cfg.head_dim)),
            k_norm: has_qk_norm.then(|| RmsNorm::unity(gqa_cfg.head_dim)),
        },
    ))
}

fn dummy_attention(
    plan: &LayerPlan,
    config: &ModelConfig,
    hidden: usize,
    quant_gs: usize,
    rope_theta: f64,
) -> AttentionModule {
    match plan.attention {
        AttentionKind::Gqa => dummy_gqa(plan, config, hidden, quant_gs),
        AttentionKind::Mla => dummy_mla(hidden, quant_gs, rope_theta),
        AttentionKind::Kda => {
            let spec = config.to_spec();
            let is_qwen = matches!(
                spec.arch,
                flm_common::ArchId::QWEN3
                    | flm_common::ArchId::QWEN35_MOE
                    | flm_common::ArchId::QWEN36_35B
            );
            let (num_heads, head_dim) = if let Some(flm_common::AttentionSpec::Kda(kda)) =
                spec.attn_cfgs.get(plan.attn_cfg.get())
                && kda.num_heads.get() > 0
                && kda.head_dim > 0
            {
                (kda.num_heads.get(), kda.head_dim)
            } else {
                (NUM_ATTENTION_HEADS, KDA_HEAD_DIM)
            };
            let proj_dim = num_heads.saturating_mul(head_dim);
            let o_quant_gs = quant_gs.min(proj_dim.max(1));
            AttentionModule::Kda(
                KdaAttention::new(
                    KdaProjections {
                        q_proj: QuantLinear::zeros_with_group_size(hidden, proj_dim, quant_gs),
                        k_proj: QuantLinear::zeros_with_group_size(hidden, proj_dim, quant_gs),
                        v_proj: QuantLinear::zeros_with_group_size(hidden, proj_dim, quant_gs),
                        f_proj: QuantLinear::zeros_with_group_size(hidden, proj_dim, quant_gs),
                        b_proj: QuantLinear::zeros_with_group_size(hidden, num_heads, quant_gs),
                        g_proj: QuantLinear::zeros_with_group_size(hidden, proj_dim, quant_gs),
                        o_proj: QuantLinear::zeros_with_group_size(proj_dim, hidden, o_quant_gs),
                    },
                    KdaCpuWeights {
                        q_conv_weight: vec![0.0f32; proj_dim * 4],
                        k_conv_weight: vec![0.0f32; proj_dim * 4],
                        v_conv_weight: vec![0.0f32; proj_dim * 4],
                        a_log: vec![0.0f32; num_heads],
                        dt_bias: vec![0.0f32; proj_dim],
                        o_norm: RmsNorm::unity(head_dim),
                    },
                )
                .with_qwen_mode(is_qwen),
            )
        }
        AttentionKind::Mamba2 => {
            let spec = config.to_spec();
            let (num_heads, head_dim, d_state, conv_kernel) =
                if let Some(flm_common::AttentionSpec::Mamba2(m)) =
                    spec.attn_cfgs.get(plan.attn_cfg.get())
                    && m.num_heads.get() > 0
                    && m.head_dim > 0
                {
                    (
                        m.num_heads.get(),
                        m.head_dim,
                        m.d_state.max(1),
                        m.conv_kernel_size.max(2),
                    )
                } else {
                    let heads = NUM_ATTENTION_HEADS.max(1);
                    let hd = hidden.div_euclid(heads).max(1);
                    (
                        heads,
                        hd,
                        crate::modules::DEFAULT_MAMBA2_D_STATE,
                        crate::modules::DEFAULT_MAMBA2_CONV_KERNEL,
                    )
                };
            let d_inner = num_heads.saturating_mul(head_dim);
            AttentionModule::Mamba2(Box::new(crate::modules::Mamba2LayerWeights {
                num_heads,
                head_dim,
                d_state,
                conv_kernel,
                in_proj: vec![0.0f32; d_inner * d_inner],
                conv1d: vec![0.0f32; d_inner * conv_kernel],
                dt_proj: vec![0.0f32; num_heads * head_dim],
                dt_bias: vec![0.0f32; num_heads],
                a_log: vec![0.0f32; num_heads],
                d_skip: vec![0.0f32; num_heads],
                out_proj: vec![0.0f32; d_inner * d_inner],
            }))
        }
        AttentionKind::Rwkv7 => {
            let spec = config.to_spec();
            let (num_heads, head_dim) = if let Some(flm_common::AttentionSpec::Rwkv7(r)) =
                spec.attn_cfgs.get(plan.attn_cfg.get())
                && r.num_heads.get() > 0
                && r.head_dim > 0
            {
                (r.num_heads.get(), r.head_dim)
            } else {
                let heads = NUM_ATTENTION_HEADS.max(1);
                let hd = hidden.div_euclid(heads).max(1);
                (heads, hd)
            };
            let channels = num_heads.saturating_mul(head_dim);
            let sq = channels.saturating_mul(channels);
            AttentionModule::Rwkv7(Box::new(crate::modules::Rwkv7LayerWeights {
                num_heads,
                head_dim,
                cm_intermediate: channels,
                time_decay: vec![0.0f32; channels],
                time_first: vec![0.0f32; channels],
                time_mix: vec![0.5f32; channels],
                r_proj: vec![0.0f32; sq],
                k_proj: vec![0.0f32; sq],
                v_proj: vec![0.0f32; sq],
                o_proj: vec![0.0f32; sq],
                channel_mix_k: vec![0.5f32; channels],
                cm_key_proj: vec![0.0f32; sq],
                cm_value_proj: vec![0.0f32; sq],
                cm_receptance_proj: None,
            }))
        }
    }
}

fn dummy_mlp(plan: &LayerPlan, config: &ModelConfig, quant_gs: usize) -> MlpModule {
    let hidden = config.hidden_size;
    let dense_inter = config.intermediate_size;
    let moe_inter = config.moe_intermediate_size;
    let shared_inter = config.moe_shared_expert_intermediate_size;
    let num_experts = config.num_experts;

    match plan.mlp {
        MlpKind::Dense => MlpModule::Dense(Box::new(DenseMlp::new(
            QuantLinear::zeros_with_group_size(hidden, dense_inter, quant_gs),
            QuantLinear::zeros_with_group_size(hidden, dense_inter, quant_gs),
            QuantLinear::zeros_with_group_size(dense_inter, hidden, quant_gs),
        ))),
        MlpKind::Moe => {
            let mut experts = Vec::with_capacity(num_experts);
            for i in 0..num_experts {
                experts.push(ExpertBundle::new(
                    i,
                    QuantLinear::zeros_with_group_size(hidden, moe_inter, quant_gs),
                    QuantLinear::zeros_with_group_size(hidden, moe_inter, quant_gs),
                    QuantLinear::zeros_with_group_size(moe_inter, hidden, quant_gs),
                ));
            }
            let mut moe = MoeBlock::new(
                vec![0.01f32; num_experts * hidden],
                vec![0.0f32; num_experts],
                QuantLinear::zeros_with_group_size(hidden, shared_inter, quant_gs),
                QuantLinear::zeros_with_group_size(hidden, shared_inter, quant_gs),
                QuantLinear::zeros_with_group_size(shared_inter, hidden, quant_gs),
                experts,
            )
            .unwrap_or_else(|err| {
                assert_ne!(err.to_string(), "");
                MoeBlock::zeros(hidden, moe_inter, num_experts, 8.min(num_experts))
            });
            moe.layer_id = plan.layer_idx;
            let spec = config.to_spec();
            if let Some(flm_common::MlpSpec::Moe(m)) = spec.mlp_cfgs.get(plan.mlp_cfg.get()) {
                if m.top_k.get() > 0 {
                    moe.top_k = m.top_k.get().min(num_experts);
                } else if config.num_experts_per_tok > 0 {
                    moe.top_k = config.num_experts_per_tok.min(num_experts);
                }
                moe.is_softmax_routing =
                    matches!(m.routing, flm_common::RoutingSpec::SoftmaxTopK(_));
                if moe.is_softmax_routing {
                    moe.routed_scaling = 1.0;
                }
                match &m.routing {
                    flm_common::RoutingSpec::SigmoidGroupTopK(s) => {
                        moe.n_group = s.n_group;
                        moe.topk_group = s.topk_group;
                        moe.routed_scaling = s.scaling;
                        moe.norm_topk = s.norm_topk;
                    }
                    flm_common::RoutingSpec::SoftmaxTopK(s) => {
                        moe.norm_topk = s.norm_topk;
                    }
                    flm_common::RoutingSpec::SigmoidTopK(s) => {
                        moe.norm_topk = s.norm_topk;
                    }
                }
                if m.shared.as_ref().is_some_and(|s| s.gated) {
                    moe.shared_expert_gate = Some(vec![0.0f32; hidden]);
                }
            } else if config.num_experts_per_tok > 0 {
                moe.top_k = config.num_experts_per_tok.min(num_experts);
            }
            MlpModule::Moe(moe)
        }
    }
}

/// Create a zero-initialized dummy model for testing and benchmarking without real weights.
#[must_use]
pub fn make_dummy_model(context: Arc<dyn ComputeDevice>, config: &ModelConfig) -> Model {
    let plans = config.layer_plans();
    let hidden = config.hidden_size;
    let vocab = config.vocab_size;
    let quant_gs = config
        .quant_config()
        .map_or(QUANT_GROUP_SIZE, |q| q.group_size);
    let rope_theta = config.to_spec().rope.theta;

    let mut layers = Vec::with_capacity(plans.len());
    for plan in &plans {
        layers.push(DecoderLayer {
            layer_idx: plan.layer_idx,
            plan: *plan,
            input_layernorm: RmsNorm::unity(hidden),
            post_self_attn_layernorm: None,
            attention: dummy_attention(plan, config, hidden, quant_gs, rope_theta),
            post_attention_layernorm: RmsNorm::unity(hidden),
            post_feedforward_layernorm: None,
            mlp: dummy_mlp(plan, config, quant_gs),
            prerouter: None,
        });
    }

    let mut embed_tokens = QuantLinear::zeros_with_group_size(hidden, vocab, quant_gs);
    if let QuantBuffer::Owned(ref mut slice) = embed_tokens.biases
        && let Some(arr) = Arc::get_mut(slice)
    {
        arr.fill(half::bf16::from_f32(1.0));
    }

    let mut lm_head = QuantLinear::zeros_with_group_size(hidden, vocab, quant_gs);
    if let QuantBuffer::Owned(ref mut slice) = lm_head.biases
        && let Some(arr) = Arc::get_mut(slice)
    {
        if let Some(bias0) = arr.get_mut(0) {
            *bias0 = half::bf16::from_f32(1.0);
        }
        if let Some(bias5) = arr.get_mut(5) {
            *bias5 = half::bf16::from_f32(0.5);
        }
    }

    Model::new(
        context,
        config.clone(),
        plans,
        embed_tokens,
        layers,
        RmsNorm::unity(hidden),
        lm_head,
    )
}

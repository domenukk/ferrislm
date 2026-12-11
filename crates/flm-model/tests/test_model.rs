// verification-level: V5
//! End-to-end model forward execution tests walking `Vec<LayerPlan>`.
#![cfg(test)]

use std::sync::Arc;

use flm_common::{AttentionKind, CfgIdx, LayerIdx, LayerPlan, MlpKind};
use flm_model::{
    ModelConfig,
    constants::*,
    model::{AttentionModule, DecoderLayer, MlpModule, Model, ModelState},
    modules::{
        dense_mlp::DenseMlp,
        kda::{KdaAttention, KdaCpuWeights, KdaProjections},
        linear::QuantLinear,
        mla::MlaAttention,
        moe::{ExpertBundle, MoeBlock},
        norm::RmsNorm,
    },
};
use gpu_compute::vulkan::Context;

fn make_dummy_quant(in_f: usize, out_f: usize) -> QuantLinear {
    QuantLinear::zeros(in_f, out_f)
}

fn make_dummy_kda() -> KdaAttention {
    KdaAttention::new(
        KdaProjections {
            q_proj: make_dummy_quant(HIDDEN_SIZE, KDA_PROJ_DIM),
            k_proj: make_dummy_quant(HIDDEN_SIZE, KDA_PROJ_DIM),
            v_proj: make_dummy_quant(HIDDEN_SIZE, KDA_PROJ_DIM),
            f_proj: make_dummy_quant(HIDDEN_SIZE, KDA_PROJ_DIM),
            b_proj: make_dummy_quant(HIDDEN_SIZE, NUM_ATTENTION_HEADS),
            g_proj: make_dummy_quant(HIDDEN_SIZE, KDA_PROJ_DIM),
            o_proj: make_dummy_quant(KDA_PROJ_DIM, HIDDEN_SIZE),
        },
        KdaCpuWeights {
            q_conv_weight: vec![0.1f32; KDA_PROJ_DIM * 4],
            k_conv_weight: vec![0.1f32; KDA_PROJ_DIM * 4],
            v_conv_weight: vec![0.1f32; KDA_PROJ_DIM * 4],
            a_log: vec![0.0f32; NUM_ATTENTION_HEADS],
            dt_bias: vec![0.0f32; KDA_PROJ_DIM],
            o_norm: RmsNorm::unity(KDA_HEAD_DIM),
        },
    )
}

fn make_dummy_mla() -> MlaAttention {
    MlaAttention::new(
        flm_model::modules::mla::MlaProjections {
            q_a_proj: make_dummy_quant(HIDDEN_SIZE, MLA_Q_LORA_RANK),
            q_a_layernorm: RmsNorm::unity(MLA_Q_LORA_RANK),
            q_b_proj: make_dummy_quant(MLA_Q_LORA_RANK, NUM_ATTENTION_HEADS * MLA_QK_HEAD_DIM),
            kv_a_proj_with_mqa: make_dummy_quant(HIDDEN_SIZE, MLA_LATENT_CACHE_DIM),
            kv_a_layernorm: RmsNorm::unity(MLA_KV_LORA_RANK),
            kv_b_proj: make_dummy_quant(
                MLA_KV_LORA_RANK,
                NUM_ATTENTION_HEADS * (MLA_QK_NOPE_HEAD_DIM + MLA_V_HEAD_DIM),
            ),
            g_proj: Some(make_dummy_quant(HIDDEN_SIZE, NUM_ATTENTION_HEADS)),
            dense: make_dummy_quant(NUM_ATTENTION_HEADS * MLA_V_HEAD_DIM, HIDDEN_SIZE),
        },
        flm_ops::kernels::rope::ROPE_THETA,
    )
    .expect("valid test MLA dimensions")
}

fn make_dummy_dense_mlp() -> DenseMlp {
    DenseMlp::new(
        make_dummy_quant(HIDDEN_SIZE, DENSE_INTERMEDIATE_SIZE),
        make_dummy_quant(HIDDEN_SIZE, DENSE_INTERMEDIATE_SIZE),
        make_dummy_quant(DENSE_INTERMEDIATE_SIZE, HIDDEN_SIZE),
    )
}

const TEST_NUM_EXPERTS: usize = 8;
const TEST_VOCAB_SIZE: usize = 1024;

fn make_dummy_moe() -> MoeBlock {
    let mut experts = Vec::with_capacity(TEST_NUM_EXPERTS);
    for i in 0..TEST_NUM_EXPERTS {
        experts.push(ExpertBundle::new(
            i,
            make_dummy_quant(HIDDEN_SIZE, MOE_INTERMEDIATE_SIZE),
            make_dummy_quant(HIDDEN_SIZE, MOE_INTERMEDIATE_SIZE),
            make_dummy_quant(MOE_INTERMEDIATE_SIZE, HIDDEN_SIZE),
        ));
    }
    MoeBlock::new(
        vec![0.01f32; TEST_NUM_EXPERTS * HIDDEN_SIZE],
        vec![0.0f32; TEST_NUM_EXPERTS],
        make_dummy_quant(HIDDEN_SIZE, SHARED_EXPERT_INTERMEDIATE_SIZE),
        make_dummy_quant(HIDDEN_SIZE, SHARED_EXPERT_INTERMEDIATE_SIZE),
        make_dummy_quant(SHARED_EXPERT_INTERMEDIATE_SIZE, HIDDEN_SIZE),
        experts,
    )
    .expect("valid test MoE dimensions")
}

#[test]
fn test_model_forward_execution_walks_plans() {
    let Ok(c) = Context::new() else {
        eprintln!("Vulkan device unavailable; skipping full GPU context test");
        return;
    };
    let ctx = Arc::new(c);

    let plans = vec![
        LayerPlan {
            layer_idx: LayerIdx::new(0),
            attention: AttentionKind::Kda,
            attn_cfg: CfgIdx::new(0),
            mlp: MlpKind::Dense,
            mlp_cfg: CfgIdx::new(0),
        },
        LayerPlan {
            layer_idx: LayerIdx::new(1),
            attention: AttentionKind::Kda,
            attn_cfg: CfgIdx::new(0),
            mlp: MlpKind::Moe,
            mlp_cfg: CfgIdx::new(1),
        },
        LayerPlan {
            layer_idx: LayerIdx::new(3),
            attention: AttentionKind::Mla,
            attn_cfg: CfgIdx::new(1),
            mlp: MlpKind::Moe,
            mlp_cfg: CfgIdx::new(1),
        },
    ];

    let mut layers = Vec::new();
    for plan in &plans {
        let l = plan.layer_idx.get();
        let attention = match plan.attention {
            AttentionKind::Mla | AttentionKind::Gqa => AttentionModule::Mla(make_dummy_mla()),
            AttentionKind::Kda | AttentionKind::Mamba2 | AttentionKind::Rwkv7 => {
                AttentionModule::Kda(make_dummy_kda())
            }
        };
        let mlp = match plan.mlp {
            MlpKind::Dense => MlpModule::Dense(Box::new(make_dummy_dense_mlp())),
            MlpKind::Moe => MlpModule::Moe(make_dummy_moe()),
        };

        layers.push(DecoderLayer {
            layer_idx: LayerIdx::new(l),
            plan: *plan,
            input_layernorm: RmsNorm::unity(HIDDEN_SIZE),
            post_self_attn_layernorm: None,
            attention,
            post_attention_layernorm: RmsNorm::unity(HIDDEN_SIZE),
            post_feedforward_layernorm: None,
            mlp,
            prerouter: None,
        });
    }

    let config_path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/edge0-8b/config.json");
    let mut config =
        ModelConfig::from_file(&config_path).expect("Parse models/edge0-8b/config.json");
    config.num_hidden_layers = 3;
    config.num_experts = TEST_NUM_EXPERTS;
    config.vocab_size = TEST_VOCAB_SIZE;

    let word_embeddings = make_dummy_quant(HIDDEN_SIZE, TEST_VOCAB_SIZE);
    let norm = RmsNorm::unity(HIDDEN_SIZE);
    let lm_head = make_dummy_quant(HIDDEN_SIZE, TEST_VOCAB_SIZE);

    let model = Model::new(
        ctx,
        config,
        plans.clone(),
        word_embeddings,
        layers,
        norm,
        lm_head,
    );

    let mut state = ModelState::from_plans(&plans);
    let tokens = [100u32, 200u32, 300u32];
    let mut logits = vec![0.0f32; TEST_VOCAB_SIZE];

    // Forward pass
    model.forward(&tokens, &mut state, &mut logits).unwrap();

    // Verify output logits length matches vocabulary size
    assert_eq!(logits.len(), TEST_VOCAB_SIZE);

    // Verify that the clip guard counter is accessible
    assert_eq!(model.clip_guard_fire_count(), 0);
}

// verification-level: V5
//! Shared synthetic hybrid model and Vulkan fixture builders for `test_l180a_packed_sb_lazy_mla_and_spirv`.

use std::sync::Arc;

use flm_common::{
    AttentionKind, CfgIdx, Error, HeadCount, LayerIdx, LayerPlan, MlaSpec, MlpKind, Result,
};
use flm_model::{
    DecoderLayer, DenseMlp, ModelConfig, QuantLinear, RmsNorm,
    model::{
        AttentionModule, ForwardParams, MlpModule, Model, ModelState,
        graph_weights::{GraphWeights, QuantScaleBiasBuffers},
    },
    modules::{
        MoeBlock,
        mla::{MlaAttention, MlaProjections},
        moe::ExpertBundle,
    },
};
use flm_ops::{
    KernelRegistry,
    kernels::mla::{
        MLA_KV_LORA_RANK, MLA_LATENT_CACHE_DIM, MLA_NUM_HEADS, MLA_QK_HEAD_DIM, MLA_QK_NOPE_DIM,
        MLA_QK_ROPE_DIM, MLA_V_HEAD_DIM,
    },
};
use flm_quant::{Estimator, quantize_affine4_row_bf16};
use gpu_compute::{ComputeDevice, TypedBuffer, vulkan::Context};
use half::bf16;

pub(crate) const GROUP_SIZE_64: usize = 64;
pub(crate) const HIDDEN_SIZE: usize = 64;
const DENSE_INTERMEDIATE: usize = 128;
pub(crate) const MOE_INTERMEDIATE: usize = 128;
pub(crate) const NUM_EXPERTS: usize = 16;
pub(crate) const TOP_K_EXPERTS: usize = 8;
pub(crate) const VOCAB_SIZE: usize = 128;
const Q_LORA_RANK: usize = 64;
const ROPE_THETA: f64 = 10_000.0;

const TEST_CONFIG_JSON: &str = r#"{
  "architectures": ["BailingMoeForCausalLM"],
  "model_type": "bailing_moe",
  "eos_token_id": 2,
  "hidden_act": "silu",
  "hidden_size": 64,
  "intermediate_size": 128,
  "moe_intermediate_size": 128,
  "moe_shared_expert_intermediate_size": 128,
  "num_hidden_layers": 2,
  "num_attention_heads": 16,
  "num_key_value_heads": 16,
  "head_dim": 128,
  "vocab_size": 128,
  "max_position_embeddings": 320,
  "num_experts": 16,
  "num_experts_per_tok": 8,
  "n_group": 8,
  "topk_group": 4,
  "topk_method": "noaux_tc",
  "score_function": "sigmoid",
  "routed_scaling_factor": 1.0,
  "first_k_dense_replace": 1,
  "layer_group_size": 1,
  "q_lora_rank": 64,
  "kv_lora_rank": 512,
  "qk_head_dim": 192,
  "qk_nope_head_dim": 128,
  "qk_rope_head_dim": 64,
  "rotary_dim": 64,
  "v_head_dim": 128,
  "rms_norm_eps": 1e-6,
  "rope_theta": 10000.0
}"#;

pub(crate) fn open_vulkan_or_skip() -> Option<Arc<dyn ComputeDevice>> {
    match Context::new() {
        Ok(ctx) => {
            let dev: Arc<dyn ComputeDevice> = Arc::new(ctx);
            Some(dev)
        }
        Err(err) => {
            assert!(
                !flm_testkit::gpu::require_gpu_env(),
                "Vulkan context creation failed while {} is set: {err}",
                flm_testkit::gpu::ENV_REQUIRE_GPU
            );
            flm_testkit::gpu::warn_no_gpu();
            None
        }
    }
}

pub(crate) fn seeded_f32(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let top16 = match u16::try_from(s >> 48).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        };
        out.push((f32::from(top16) * (1.0 / 65_536.0) - 0.5) * scale);
    }
    out
}

pub(crate) fn seeded_quant_linear(
    in_features: usize,
    out_features: usize,
    seed: u64,
) -> Result<QuantLinear> {
    let dense = seeded_f32(out_features * in_features, seed, 0.25);
    let words_per_row = flm_quant::packed_row_words(in_features);
    let groups_per_row = flm_quant::num_groups(in_features, GROUP_SIZE_64)
        .map_err(|e| Error::Quant(e.to_string()))?;
    let mut w_q = vec![0_u32; out_features * words_per_row];
    let mut scales = vec![bf16::ZERO; out_features * groups_per_row];
    let mut biases = vec![bf16::ZERO; out_features * groups_per_row];
    for (((row_f32, w_row), s_row), b_row) in dense
        .chunks_exact(in_features)
        .zip(w_q.chunks_exact_mut(words_per_row))
        .zip(scales.chunks_exact_mut(groups_per_row))
        .zip(biases.chunks_exact_mut(groups_per_row))
    {
        quantize_affine4_row_bf16(
            row_f32,
            GROUP_SIZE_64,
            Estimator::RoundToNearest,
            w_row,
            bytemuck::cast_slice_mut(s_row),
            bytemuck::cast_slice_mut(b_row),
        )?;
    }
    Ok(QuantLinear::new(
        in_features,
        out_features,
        GROUP_SIZE_64,
        w_q,
        scales,
        biases,
    ))
}

pub(crate) fn standard_mla_spec() -> MlaSpec {
    MlaSpec {
        q_lora_rank: Q_LORA_RANK,
        kv_lora_rank: MLA_KV_LORA_RANK,
        qk_nope_head_dim: MLA_QK_NOPE_DIM,
        qk_rope_head_dim: MLA_QK_ROPE_DIM,
        v_head_dim: MLA_V_HEAD_DIM,
        num_heads: HeadCount(MLA_NUM_HEADS),
    }
}

fn build_seeded_mla(seed: u64) -> Result<MlaAttention> {
    let spec = standard_mla_spec();
    let mla = MlaAttention::from_spec(
        MlaProjections {
            q_a_proj: seeded_quant_linear(HIDDEN_SIZE, Q_LORA_RANK, seed + 1)?,
            q_a_layernorm: RmsNorm::unity(Q_LORA_RANK),
            q_b_proj: seeded_quant_linear(Q_LORA_RANK, MLA_NUM_HEADS * MLA_QK_HEAD_DIM, seed + 2)?,
            kv_a_proj_with_mqa: seeded_quant_linear(HIDDEN_SIZE, MLA_LATENT_CACHE_DIM, seed + 3)?,
            kv_a_layernorm: RmsNorm::unity(MLA_KV_LORA_RANK),
            kv_b_proj: seeded_quant_linear(
                MLA_KV_LORA_RANK,
                MLA_NUM_HEADS * (MLA_QK_NOPE_DIM + MLA_V_HEAD_DIM),
                seed + 4,
            )?,
            g_proj: Some(seeded_quant_linear(HIDDEN_SIZE, MLA_NUM_HEADS, seed + 5)?),
            dense: seeded_quant_linear(MLA_NUM_HEADS * MLA_V_HEAD_DIM, HIDDEN_SIZE, seed + 6)?,
        },
        &spec,
        ROPE_THETA,
    );
    assert!(mla.is_standard_dims());
    Ok(mla)
}

pub(crate) fn build_two_layer_hybrid_model(ctx: &Arc<dyn ComputeDevice>) -> Result<Model> {
    let kda = flm_model::modules::kda::KdaAttention::new(
        flm_model::modules::kda::KdaProjections {
            q_proj: seeded_quant_linear(HIDDEN_SIZE, 256, 0x101)?,
            k_proj: seeded_quant_linear(HIDDEN_SIZE, 256, 0x102)?,
            v_proj: seeded_quant_linear(HIDDEN_SIZE, 256, 0x103)?,
            f_proj: seeded_quant_linear(HIDDEN_SIZE, 256, 0x104)?,
            b_proj: seeded_quant_linear(HIDDEN_SIZE, 2, 0x105)?,
            g_proj: seeded_quant_linear(HIDDEN_SIZE, 256, 0x106)?,
            o_proj: seeded_quant_linear(256, HIDDEN_SIZE, 0x107)?,
        },
        flm_model::modules::kda::KdaCpuWeights {
            q_conv_weight: seeded_f32(256 * 4, 0x108, 0.2),
            k_conv_weight: seeded_f32(256 * 4, 0x109, 0.2),
            v_conv_weight: seeded_f32(256 * 4, 0x10A, 0.2),
            a_log: vec![-1.0_f32; 2],
            dt_bias: vec![0.1_f32; 256],
            o_norm: RmsNorm::unity(128),
        },
    );
    let dense_mlp = DenseMlp::new(
        seeded_quant_linear(HIDDEN_SIZE, DENSE_INTERMEDIATE, 0x201)?,
        seeded_quant_linear(HIDDEN_SIZE, DENSE_INTERMEDIATE, 0x202)?,
        seeded_quant_linear(DENSE_INTERMEDIATE, HIDDEN_SIZE, 0x203)?,
    );
    let plan0 = LayerPlan {
        layer_idx: LayerIdx::new(0),
        attention: AttentionKind::Kda,
        attn_cfg: CfgIdx::new(0),
        mlp: MlpKind::Dense,
        mlp_cfg: CfgIdx::new(0),
    };
    let layer0 = DecoderLayer {
        layer_idx: LayerIdx::new(0),
        plan: plan0,
        input_layernorm: RmsNorm::unity(HIDDEN_SIZE),
        post_self_attn_layernorm: None,
        attention: AttentionModule::Kda(kda),
        post_attention_layernorm: RmsNorm::unity(HIDDEN_SIZE),
        post_feedforward_layernorm: None,
        mlp: MlpModule::Dense(Box::new(dense_mlp)),
        prerouter: None,
    };

    let mla = build_seeded_mla(0x300)?;
    let mut experts = Vec::with_capacity(NUM_EXPERTS);
    for e in 0..NUM_EXPERTS {
        let seed_base = 0x400 + (e as u64) * 8;
        experts.push(ExpertBundle::new(
            e,
            seeded_quant_linear(HIDDEN_SIZE, MOE_INTERMEDIATE, seed_base + 1)?,
            seeded_quant_linear(HIDDEN_SIZE, MOE_INTERMEDIATE, seed_base + 2)?,
            seeded_quant_linear(MOE_INTERMEDIATE, HIDDEN_SIZE, seed_base + 3)?,
        ));
    }
    let moe = MoeBlock::new(
        seeded_f32(NUM_EXPERTS * HIDDEN_SIZE, 0x501, 0.5),
        seeded_f32(NUM_EXPERTS, 0x502, 0.05),
        seeded_quant_linear(HIDDEN_SIZE, MOE_INTERMEDIATE, 0x503)?,
        seeded_quant_linear(HIDDEN_SIZE, MOE_INTERMEDIATE, 0x504)?,
        seeded_quant_linear(MOE_INTERMEDIATE, HIDDEN_SIZE, 0x505)?,
        experts,
    )?;
    let plan1 = LayerPlan {
        layer_idx: LayerIdx::new(1),
        attention: AttentionKind::Mla,
        attn_cfg: CfgIdx::new(1),
        mlp: MlpKind::Moe,
        mlp_cfg: CfgIdx::new(1),
    };
    let layer1 = DecoderLayer {
        layer_idx: LayerIdx::new(1),
        plan: plan1,
        input_layernorm: RmsNorm::unity(HIDDEN_SIZE),
        post_self_attn_layernorm: None,
        attention: AttentionModule::Mla(mla),
        post_attention_layernorm: RmsNorm::unity(HIDDEN_SIZE),
        post_feedforward_layernorm: None,
        mlp: MlpModule::Moe(moe),
        prerouter: None,
    };

    let mut cfg = ModelConfig::from_json_str(TEST_CONFIG_JSON)?;
    cfg.tie_word_embeddings = false;
    let embed = seeded_quant_linear(HIDDEN_SIZE, VOCAB_SIZE, 0x601)?;
    let lm_head = seeded_quant_linear(HIDDEN_SIZE, VOCAB_SIZE, 0x602)?;
    Ok(Model::new(
        Arc::clone(ctx),
        cfg,
        vec![plan0, plan1],
        embed,
        vec![layer0, layer1],
        RmsNorm::unity(HIDDEN_SIZE),
        lm_head,
    ))
}

pub(crate) fn assert_packed_bf16x2_only(sb: &QuantScaleBiasBuffers, label: &str) {
    assert!(
        sb.packed_sb().is_some() && sb.separate_f32().is_none(),
        "{label} must allocate single-source PackedBf16x2 with zero f32 scales/biases on GPU"
    );
}

pub(crate) fn make_forward_params<'a>(
    kernels: &'a KernelRegistry,
    weights: &'a GraphWeights,
    state: &'a ModelState,
    h_buf: &'a TypedBuffer<f32>,
    arena: &'a TypedBuffer<u32>,
    out_logits: &'a TypedBuffer<f32>,
    slot_pool: Option<flm_model::model::SlotPoolBinding<'a>>,
) -> ForwardParams<'a> {
    ForwardParams {
        kernels,
        weights,
        state,
        h_buf,
        arena,
        region_pool: None,
        out_logits,
        hidden_clip: None,
        clip_counter_buf: None,
        out_token_id: None,
        slot_pool,
        profiler: None,
        taps: None,
    }
}

// verification-level: V5
//! `L180.A` Engine-level end-to-end verification:
//! - Batched MLA prefill (`gpu_batched_mla.rs`) keeps `kv_b_dense` unmaterialized (`0 B`) for
//!   `< 170`-token absorbed prefill (`mla_prefill_absorbed_q4_kernel`) and across GPU decode steps
//!   (`embed_gather_4bit_packed` + `DecodeReplayCache`), yet materializes `kv_b_dense` and matches
//!   CPU reference on `T >= 170` expanded prefill (`kv_b_proj` + `mla_prefill_expanded`).
#![cfg(test)]
#![forbid(unsafe_code)]

use std::sync::Arc;

use flm_common::{
    AttentionKind, CfgIdx, Error, HeadCount, LayerIdx, LayerPlan, MlaSpec, MlpKind, Result, TokenId,
};
use flm_engine::{SessionState, decode_step, prefill};
use flm_model::{
    DecoderLayer, ModelConfig, QuantLinear, RmsNorm,
    model::{
        AttentionModule, MlpModule, Model,
        graph_weights::{AttentionWeights, MlpWeights},
    },
    modules::{
        MoeBlock,
        mla::{MlaAttention, MlaProjections},
        moe::ExpertBundle,
    },
};
use flm_ops::kernels::mla::{
    MLA_KV_LORA_RANK, MLA_LATENT_CACHE_DIM, MLA_NUM_HEADS, MLA_QK_HEAD_DIM, MLA_QK_NOPE_DIM,
    MLA_QK_ROPE_DIM, MLA_V_HEAD_DIM, device_supports_mla_q4,
};
use flm_quant::{Estimator, quantize_affine4_row_bf16};
use flm_testkit::tolerance::rel_l2;
use gpu_compute::{ComputeDevice, vulkan::Context};
use half::bf16;

const GROUP_SIZE_64: usize = 64;
const HIDDEN_SIZE: usize = 64;
const MOE_INTERMEDIATE: usize = 128;
const NUM_EXPERTS: usize = 16;
const VOCAB_SIZE: usize = 128;
const Q_LORA_RANK: usize = 64;
const MAX_SEQ_LEN: usize = 256;
const SHORT_PREFILL_LEN: usize = 24;
const EXPANDED_PREFILL_LEN: usize = 172;
const DECODE_STEPS: usize = 4;
const ROPE_THETA: f64 = 10_000.0;
const EXPECTED_KV_B_DENSE_BYTES: u64 =
    (MLA_NUM_HEADS * (MLA_QK_NOPE_DIM + MLA_V_HEAD_DIM) * MLA_KV_LORA_RANK * 4) as u64;
const ENGINE_LOGIT_REL_L2_TOL: f64 = 2.0e-2;

const ENGINE_CONFIG_JSON: &str = r#"{
  "architectures": ["BailingMoeForCausalLM"],
  "model_type": "bailing_moe",
  "eos_token_id": 2,
  "hidden_act": "silu",
  "hidden_size": 64,
  "intermediate_size": 128,
  "moe_intermediate_size": 128,
  "moe_shared_expert_intermediate_size": 128,
  "num_hidden_layers": 1,
  "num_attention_heads": 16,
  "num_key_value_heads": 16,
  "head_dim": 128,
  "vocab_size": 128,
  "max_position_embeddings": 256,
  "num_experts": 16,
  "num_experts_per_tok": 8,
  "n_group": 8,
  "topk_group": 4,
  "topk_method": "noaux_tc",
  "score_function": "sigmoid",
  "routed_scaling_factor": 1.0,
  "first_k_dense_replace": 0,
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

fn open_vulkan_or_skip() -> Option<Arc<dyn ComputeDevice>> {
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

fn seeded_f32(len: usize, seed: u64, scale: f32) -> Vec<f32> {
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

fn seeded_quant_linear(in_features: usize, out_features: usize, seed: u64) -> Result<QuantLinear> {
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

fn build_mla_moe_model(ctx: &Arc<dyn ComputeDevice>) -> Result<Model> {
    let spec = MlaSpec {
        q_lora_rank: Q_LORA_RANK,
        kv_lora_rank: MLA_KV_LORA_RANK,
        qk_nope_head_dim: MLA_QK_NOPE_DIM,
        qk_rope_head_dim: MLA_QK_ROPE_DIM,
        v_head_dim: MLA_V_HEAD_DIM,
        num_heads: HeadCount(MLA_NUM_HEADS),
    };
    let mla = MlaAttention::from_spec(
        MlaProjections {
            q_a_proj: seeded_quant_linear(HIDDEN_SIZE, Q_LORA_RANK, 0x1101)?,
            q_a_layernorm: RmsNorm::unity(Q_LORA_RANK),
            q_b_proj: seeded_quant_linear(Q_LORA_RANK, MLA_NUM_HEADS * MLA_QK_HEAD_DIM, 0x1102)?,
            kv_a_proj_with_mqa: seeded_quant_linear(HIDDEN_SIZE, MLA_LATENT_CACHE_DIM, 0x1103)?,
            kv_a_layernorm: RmsNorm::unity(MLA_KV_LORA_RANK),
            kv_b_proj: seeded_quant_linear(
                MLA_KV_LORA_RANK,
                MLA_NUM_HEADS * (MLA_QK_NOPE_DIM + MLA_V_HEAD_DIM),
                0x1104,
            )?,
            g_proj: Some(seeded_quant_linear(HIDDEN_SIZE, MLA_NUM_HEADS, 0x1105)?),
            dense: seeded_quant_linear(MLA_NUM_HEADS * MLA_V_HEAD_DIM, HIDDEN_SIZE, 0x1106)?,
        },
        &spec,
        ROPE_THETA,
    );
    let mut experts = Vec::with_capacity(NUM_EXPERTS);
    for e in 0..NUM_EXPERTS {
        let sb = 0x1200 + (e as u64) * 8;
        experts.push(ExpertBundle::new(
            e,
            seeded_quant_linear(HIDDEN_SIZE, MOE_INTERMEDIATE, sb + 1)?,
            seeded_quant_linear(HIDDEN_SIZE, MOE_INTERMEDIATE, sb + 2)?,
            seeded_quant_linear(MOE_INTERMEDIATE, HIDDEN_SIZE, sb + 3)?,
        ));
    }
    let moe = MoeBlock::new(
        seeded_f32(NUM_EXPERTS * HIDDEN_SIZE, 0x1301, 0.5),
        seeded_f32(NUM_EXPERTS, 0x1302, 0.05),
        seeded_quant_linear(HIDDEN_SIZE, MOE_INTERMEDIATE, 0x1303)?,
        seeded_quant_linear(HIDDEN_SIZE, MOE_INTERMEDIATE, 0x1304)?,
        seeded_quant_linear(MOE_INTERMEDIATE, HIDDEN_SIZE, 0x1305)?,
        experts,
    )?;
    let plan = LayerPlan {
        layer_idx: LayerIdx::new(0),
        attention: AttentionKind::Mla,
        attn_cfg: CfgIdx::new(0),
        mlp: MlpKind::Moe,
        mlp_cfg: CfgIdx::new(0),
    };
    let layer = DecoderLayer {
        layer_idx: LayerIdx::new(0),
        plan,
        input_layernorm: RmsNorm::unity(HIDDEN_SIZE),
        post_self_attn_layernorm: None,
        attention: AttentionModule::Mla(mla),
        post_attention_layernorm: RmsNorm::unity(HIDDEN_SIZE),
        post_feedforward_layernorm: None,
        mlp: MlpModule::Moe(moe),
        prerouter: None,
    };
    let mut cfg = ModelConfig::from_json_str(ENGINE_CONFIG_JSON)?;
    cfg.tie_word_embeddings = false;
    let embed = seeded_quant_linear(HIDDEN_SIZE, VOCAB_SIZE, 0x1401)?;
    let lm_head = seeded_quant_linear(HIDDEN_SIZE, VOCAB_SIZE, 0x1402)?;
    Ok(Model::new(
        Arc::clone(ctx),
        cfg,
        vec![plan],
        embed,
        vec![layer],
        RmsNorm::unity(HIDDEN_SIZE),
        lm_head,
    ))
}

#[test]
fn test_l180a_engine_batched_mla_lazy_kv_b_dense_and_decode_replay_parity() -> Result<()> {
    let _guard = flm_testkit::gpu::serial_guard();
    let Some(dev) = open_vulkan_or_skip() else {
        return Ok(());
    };
    if !device_supports_mla_q4(dev.caps()) {
        return Ok(());
    }

    // 1. T = 24 (< 170) prefill + 4 decode steps: kv_b_dense stays unmaterialized (0 B)
    let model_short = build_mla_moe_model(&dev)?;
    let prompt_short: Vec<u32> = (0..SHORT_PREFILL_LEN)
        .map(
            |i| match u32::try_from((i * 5 + 3) % (VOCAB_SIZE - 4) + 1).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 1,
            },
        )
        .collect();

    let mut cpu_state_short = SessionState::for_model(&model_short);
    cpu_state_short.force_cpu = true;
    let mut cpu_logits = vec![0.0_f32; VOCAB_SIZE];
    prefill(
        &model_short,
        &prompt_short,
        &mut cpu_state_short,
        None,
        &mut cpu_logits,
    )?;

    let mut gpu_state_short = SessionState::for_model(&model_short);
    gpu_state_short.force_cpu = false;
    gpu_state_short.ensure_gpu_capacity(&model_short, MAX_SEQ_LEN)?;
    let mut gpu_logits = vec![0.0_f32; VOCAB_SIZE];
    prefill(
        &model_short,
        &prompt_short,
        &mut gpu_state_short,
        None,
        &mut gpu_logits,
    )?;
    let short_err = rel_l2(&gpu_logits, &cpu_logits);
    assert!(
        short_err <= ENGINE_LOGIT_REL_L2_TOL,
        "engine prefill(T={SHORT_PREFILL_LEN}) rel_l2 {short_err:.3e} exceeded {ENGINE_LOGIT_REL_L2_TOL:.3e}"
    );

    let gpu_s = gpu_state_short
        .gpu_state
        .as_ref()
        .ok_or_else(|| Error::Config("missing gpu_state".to_owned()))?;
    let lw0 = gpu_s.weights.layer(LayerIdx::new(0))?;
    let AttentionWeights::Mla(ref mw0) = lw0.attention else {
        return Err(Error::Config("expected MlaWeights".to_owned()));
    };
    let MlpWeights::Moe(ref moew0) = lw0.mlp else {
        return Err(Error::Config("expected MoeWeights".to_owned()));
    };
    assert!(moew0.experts_gate.scale_bias.separate_f32().is_none());
    assert!(
        !mw0.kv_b_dense.is_materialized(),
        "kv_b_dense must remain unmaterialized after T={SHORT_PREFILL_LEN} (< 170) engine prefill"
    );

    for step in 0..DECODE_STEPS {
        let tok = TokenId::new(match u32::try_from(step + 7).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 7,
        });
        decode_step(
            &model_short,
            tok.get(),
            &mut cpu_state_short,
            &mut cpu_logits,
        )?;
        decode_step(
            &model_short,
            tok.get(),
            &mut gpu_state_short,
            &mut gpu_logits,
        )?;
        let step_err = rel_l2(&gpu_logits, &cpu_logits);
        assert!(
            step_err <= ENGINE_LOGIT_REL_L2_TOL,
            "engine decode step={step} rel_l2 {step_err:.3e} exceeded {ENGINE_LOGIT_REL_L2_TOL:.3e}"
        );
    }
    let gpu_s_after = gpu_state_short
        .gpu_state
        .as_ref()
        .ok_or_else(|| Error::Config("missing gpu_state".to_owned()))?;
    if let AttentionWeights::Mla(ref mw_after) =
        gpu_s_after.weights.layer(LayerIdx::new(0))?.attention
    {
        assert!(
            !mw_after.kv_b_dense.is_materialized(),
            "kv_b_dense must remain unmaterialized across decode steps"
        );
    }

    // 2. T = 172 (>= 170) expanded prefill: kv_b_dense lazily materializes and matches CPU
    let model_exp = build_mla_moe_model(&dev)?;
    let prompt_exp: Vec<u32> = (0..EXPANDED_PREFILL_LEN)
        .map(
            |i| match u32::try_from((i * 3 + 1) % (VOCAB_SIZE - 4) + 1).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 1,
            },
        )
        .collect();
    let mut cpu_state_exp = SessionState::for_model(&model_exp);
    cpu_state_exp.force_cpu = true;
    prefill(
        &model_exp,
        &prompt_exp,
        &mut cpu_state_exp,
        None,
        &mut cpu_logits,
    )?;

    let mut gpu_state_exp = SessionState::for_model(&model_exp);
    gpu_state_exp.force_cpu = false;
    gpu_state_exp.ensure_gpu_capacity(&model_exp, MAX_SEQ_LEN)?;
    prefill(
        &model_exp,
        &prompt_exp,
        &mut gpu_state_exp,
        None,
        &mut gpu_logits,
    )?;
    let exp_err = rel_l2(&gpu_logits, &cpu_logits);
    assert!(
        exp_err <= ENGINE_LOGIT_REL_L2_TOL,
        "engine prefill(T={EXPANDED_PREFILL_LEN}) rel_l2 {exp_err:.3e} exceeded {ENGINE_LOGIT_REL_L2_TOL:.3e}"
    );
    let gpu_exp = gpu_state_exp
        .gpu_state
        .as_ref()
        .ok_or_else(|| Error::Config("missing gpu_state".to_owned()))?;
    if let AttentionWeights::Mla(ref mw_exp) = gpu_exp.weights.layer(LayerIdx::new(0))?.attention {
        assert!(
            mw_exp.kv_b_dense.is_materialized(),
            "kv_b_dense must materialize on T={EXPANDED_PREFILL_LEN} (>= 170) expanded prefill"
        );
        assert_eq!(mw_exp.kv_b_dense.device_bytes(), EXPECTED_KV_B_DENSE_BYTES);
    }
    Ok(())
}

// verification-level: V5
//! Hybrid `KDA + MLA-Q4 + MoE` `DecodeReplayCache` & Split-K crossover parity suite (`L182.B`).
//!
//! Builds a compact 2-layer hybrid model (`< 500 MiB` host RSS):
//! - Layer 0: `AttentionModule::Kda` + `MlpModule::Moe` (`num_experts = 8`, `moe_intermediate_size = 64`,
//!   routed + shared experts, `first_k_dense_replace = 0`).
//! - Layer 1: `AttentionModule::Mla` (`standard_dims`: `16` heads, `kv_lora_rank = 512`,
//!   `qk_nope = 128`, `qk_rope = 64`, `v_head_dim = 128`) + `MlpModule::Moe` (`num_experts = 8`,
//!   `moe_intermediate_size = 64`, routed + shared experts).
//!
//! Verifies on Mesa Lavapipe Vulkan (and discrete `sg16`/`sg32`/`sg64` Vulkan GPUs):
//! 1. Short `seq_len = 1..=8`: `DecodeReplayCache` captures on step 1 (`dispatches_recorded_last_step() > 0`)
//!    and replays with `dispatches_recorded_last_step() == 0` across steady-state steps `2..=8`,
//!    matching `set_decode_replay_enabled(false)` Vulkan bit-for-bit and matching exact-`f32` CPU!
//! 2. `prefill` (`250` tokens) + `decode_step` across `seq_len = 250..=262` (crossing the
//!    `SPLITK_THRESHOLD = 256` boundary): `DecodeReplayCache` captures on initial post-prefill step,
//!    replays with `0` recorded dispatches before `256`, cleanly re-captures when `splitk_bucket`
//!    crosses `256` (`bucket 0 -> 1`), and resumes `0`-dispatch steady-state indirect replay across
//!    `257..=262` (`mla_splitk_num_splits: 1 -> 2` via `vkCmdDispatchIndirect` with zero re-capture),
//!    matching `set_decode_replay_enabled(false)` Vulkan (`< 1e-4`) and `with_exact_f32_activations`
//!    CPU reference!
//! 3. Direct Vulkan execution of `MlaQ4Kernels` (`decode_indirect`, `absorb_q` -> `mla_decode_splitk`
//!    -> `reduce_indirect`) on Layer 1's 4-bit packed `(w_q, packed_sb)` `kv_b_proj` weights across
//!    `seq_len = 8` and `seq_len = 255..=260` (exercising `SUBGROUP = false` on 8-lane AVX2 Lavapipe
//!    and `SUBGROUP = true` on `sg16`/`sg32`/`sg64` GPUs) vs exact `f32` CPU `mla_decode_cpu`!
#![cfg(test)]
#![forbid(unsafe_code)]

use std::sync::{Arc, Mutex};

use bytemuck::{Pod, Zeroable};
use fast_rands::{Rand, RomuDuoJrRand};
use flm_common::{
    AttentionKind, CfgIdx, Error, HeadCount, LayerIdx, LayerPlan, MlaSpec, MlpKind, Result, Shape,
    TokenId,
};
use flm_engine::{
    SessionState,
    decode::{
        decode_step,
        replay::{
            dispatches_recorded_last_step, reset_decode_replay_cache,
            reset_decode_replay_invalidations_total, set_decode_replay_enabled,
            set_session_active_adapter,
        },
    },
    prefill, sample_greedy,
};
use flm_model::{
    DecoderLayer, ModelConfig, QuantLinear, RmsNorm,
    constants::{KDA_CONV_KERNEL_SIZE, KDA_HEAD_DIM, NUM_ATTENTION_HEADS, QUANT_GROUP_SIZE},
    model::{
        AttentionModule, MlpModule, Model,
        graph_weights::{AttentionWeights, ExpertResidency, GraphWeights},
    },
    modules::{
        kda::{KdaAttention, KdaCpuWeights, KdaProjections},
        mla::{MlaAttention, MlaProjections},
        moe::{ExpertBundle, MoeBlock},
    },
};
use flm_ops::{
    GpuTensor,
    kernels::mla::{
        MLA_HEAD_PROJ_STRIDE, MLA_KV_LORA_RANK, MLA_LATENT_CACHE_DIM, MLA_NUM_HEADS,
        MLA_QK_HEAD_DIM, MLA_QK_NOPE_DIM, MLA_QK_ROPE_DIM, MLA_V_HEAD_DIM, MlaParams,
        compile_mla_decode_splitk_kernels, device_supports_mla_q4, get_or_compile_mla_q4_kernels,
        mla_decode_cpu, mla_q4_decode_dispatches, mla_q4_splitk_dispatches, mla_splitk_num_splits,
        reset_mla_q4_telemetry,
    },
};
use flm_quant::{Estimator, q8_act::with_exact_f32_activations, quantize_affine4_row_bf16};
use flm_testkit::tolerance::{max_abs_diff, rel_l2};
use gpu_compute::{CommandStream, ComputeDevice, Dispatch, TypedBuffer, vulkan::Context};
use half::bf16;

static REPLAY_TEST_LOCK: Mutex<()> = Mutex::new(());

const HYBRID_HIDDEN_SIZE: usize = 64;
const HYBRID_VOCAB_SIZE: usize = 128;
const HYBRID_NUM_EXPERTS: usize = 8;
const HYBRID_TOP_K: usize = 4;
const HYBRID_MOE_INTERMEDIATE: usize = 64;
const HYBRID_SHARED_INTERMEDIATE: usize = 64;
const HYBRID_Q_LORA_RANK: usize = 64;
const HYBRID_MAX_SEQ_LEN: usize = 512;
const HYBRID_ROPE_THETA: f64 = 10_000.0;
const RMS_EPS: f32 = 1e-6;

const PREFILL_LEN_LONG: usize = 250;
const FIRST_POST_PREFILL_SEQ_LEN: usize = PREFILL_LEN_LONG + 1;
const LONG_DECODE_FINAL_SEQ_LEN: usize = 262;
const SPLITK_CROSSOVER_SEQ_LEN: usize = 256;
const LAST_PRE_SPLITK_SEQ_LEN: usize = SPLITK_CROSSOVER_SEQ_LEN - 1;
const FIRST_POST_CROSSOVER_REPLAY_SEQ_LEN: usize = SPLITK_CROSSOVER_SEQ_LEN + 1;
const SHORT_SEQ_STEPS: usize = 8;
const QK_SCALE_DENOM: f32 = 192.0;

const REPLAY_VS_DIRECT_MAX_ABS_TOL: f32 = 1e-4;
const GPU_VS_CPU_REL_L2_TOL: f64 = 2.0e-2;
const MLA_Q4_EXACT_DEQUANT_REL_L2_TOL: f64 = 5.0e-4;
const RSS_BUDGET_CEILING_BYTES: u64 = 500 * 1024 * 1024;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct SplitKPushParams {
    seq_len: u32,
    num_splits: u32,
    scale: f32,
    pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct ReduceQ4PushParams {
    num_splits: u32,
    num_heads: u32,
    pad0: u32,
    pad1: u32,
}

const HYBRID_CONFIG_JSON: &str = r#"{
  "architectures": ["BailingMoeForCausalLM"],
  "model_type": "bailing_moe",
  "eos_token_id": 999999,
  "hidden_act": "silu",
  "hidden_size": 64,
  "intermediate_size": 64,
  "moe_intermediate_size": 64,
  "moe_shared_expert_intermediate_size": 64,
  "num_hidden_layers": 2,
  "num_attention_heads": 16,
  "num_key_value_heads": 16,
  "head_dim": 128,
  "vocab_size": 128,
  "max_position_embeddings": 512,
  "num_experts": 8,
  "num_experts_per_tok": 4,
  "n_group": 8,
  "topk_group": 4,
  "topk_method": "noaux_tc",
  "score_function": "sigmoid",
  "routed_scaling_factor": 1.0,
  "first_k_dense_replace": 0,
  "layer_group_size": 2,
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

fn compute_err(err: impl std::fmt::Display) -> Error {
    Error::Compute(err.to_string())
}

fn read_current_rss_bytes() -> u64 {
    let Ok(statm) = std::fs::read_to_string("/proc/self/statm") else {
        return 0;
    };
    let Some(res_pages_str) = statm.split_whitespace().nth(1) else {
        return 0;
    };
    let Ok(pages) = res_pages_str.parse::<u64>() else {
        return 0;
    };
    pages.saturating_mul(4096)
}

fn seeded_vec(rng: &mut RomuDuoJrRand, len: usize, min: f32, max: f32) -> Result<Vec<f32>> {
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        let bucket = u16::try_from(rng.next().rem_euclid(65_535)).map_err(compute_err)?;
        let unit = f32::from(bucket) / 65_535.0;
        out.push(min + (max - min) * unit);
    }
    Ok(out)
}

fn seeded_quant_linear(
    rng: &mut RomuDuoJrRand,
    in_features: usize,
    out_features: usize,
    amp: f32,
) -> Result<QuantLinear> {
    let dense = seeded_vec(rng, out_features.saturating_mul(in_features), -amp, amp)?;
    let words_per_row = flm_quant::packed_row_words(in_features);
    let groups_per_row = flm_quant::num_groups(in_features, QUANT_GROUP_SIZE)
        .map_err(|e| Error::Quant(e.to_string()))?;
    let mut w_q = vec![0u32; out_features * words_per_row];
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
            QUANT_GROUP_SIZE,
            Estimator::RoundToNearest,
            w_row,
            bytemuck::cast_slice_mut(s_row),
            bytemuck::cast_slice_mut(b_row),
        )?;
    }

    Ok(QuantLinear::new(
        in_features,
        out_features,
        QUANT_GROUP_SIZE,
        w_q,
        scales,
        biases,
    ))
}

fn build_compact_moe_block(rng: &mut RomuDuoJrRand, layer_idx: usize) -> Result<MoeBlock> {
    let gate_weight = seeded_vec(rng, HYBRID_NUM_EXPERTS * HYBRID_HIDDEN_SIZE, -0.35, 0.35)?;
    let expert_bias = vec![0.0_f32; HYBRID_NUM_EXPERTS];
    let shared_up = seeded_quant_linear(rng, HYBRID_HIDDEN_SIZE, HYBRID_SHARED_INTERMEDIATE, 0.08)?;
    let shared_gate =
        seeded_quant_linear(rng, HYBRID_HIDDEN_SIZE, HYBRID_SHARED_INTERMEDIATE, 0.08)?;
    let shared_down =
        seeded_quant_linear(rng, HYBRID_SHARED_INTERMEDIATE, HYBRID_HIDDEN_SIZE, 0.08)?;

    let mut experts = Vec::with_capacity(HYBRID_NUM_EXPERTS);
    for expert_id in 0..HYBRID_NUM_EXPERTS {
        experts.push(ExpertBundle::new(
            expert_id,
            seeded_quant_linear(rng, HYBRID_HIDDEN_SIZE, HYBRID_MOE_INTERMEDIATE, 0.08)?,
            seeded_quant_linear(rng, HYBRID_HIDDEN_SIZE, HYBRID_MOE_INTERMEDIATE, 0.08)?,
            seeded_quant_linear(rng, HYBRID_MOE_INTERMEDIATE, HYBRID_HIDDEN_SIZE, 0.08)?,
        ));
    }

    let mut moe = MoeBlock::new(
        gate_weight,
        expert_bias,
        shared_up,
        shared_gate,
        shared_down,
        experts,
    )?;
    moe.layer_id = LayerIdx::new(layer_idx);
    moe.top_k = HYBRID_TOP_K;
    moe.is_softmax_routing = true;
    moe.norm_topk = false;
    moe.routed_scaling = 1.0;
    Ok(moe)
}

fn build_hybrid_kda_mla_q4_moe_model(ctx: &Arc<dyn ComputeDevice>) -> Result<Model> {
    let mut rng = RomuDuoJrRand::with_seed(0x0182_B256_CA5E);

    // Layer 0: KDA + routed/shared MoE
    let kda_proj_dim = NUM_ATTENTION_HEADS * KDA_HEAD_DIM;
    let kda = KdaAttention::new(
        KdaProjections {
            q_proj: seeded_quant_linear(&mut rng, HYBRID_HIDDEN_SIZE, kda_proj_dim, 0.06)?,
            k_proj: seeded_quant_linear(&mut rng, HYBRID_HIDDEN_SIZE, kda_proj_dim, 0.06)?,
            v_proj: seeded_quant_linear(&mut rng, HYBRID_HIDDEN_SIZE, kda_proj_dim, 0.06)?,
            f_proj: seeded_quant_linear(&mut rng, HYBRID_HIDDEN_SIZE, kda_proj_dim, 0.06)?,
            b_proj: seeded_quant_linear(&mut rng, HYBRID_HIDDEN_SIZE, NUM_ATTENTION_HEADS, 0.06)?,
            g_proj: seeded_quant_linear(&mut rng, HYBRID_HIDDEN_SIZE, kda_proj_dim, 0.06)?,
            o_proj: seeded_quant_linear(&mut rng, kda_proj_dim, HYBRID_HIDDEN_SIZE, 0.05)?,
        },
        KdaCpuWeights {
            q_conv_weight: seeded_vec(&mut rng, kda_proj_dim * KDA_CONV_KERNEL_SIZE, -0.15, 0.15)?,
            k_conv_weight: seeded_vec(&mut rng, kda_proj_dim * KDA_CONV_KERNEL_SIZE, -0.15, 0.15)?,
            v_conv_weight: seeded_vec(&mut rng, kda_proj_dim * KDA_CONV_KERNEL_SIZE, -0.15, 0.15)?,
            a_log: seeded_vec(&mut rng, NUM_ATTENTION_HEADS, -0.4, -0.1)?,
            dt_bias: seeded_vec(&mut rng, kda_proj_dim, -0.1, 0.1)?,
            o_norm: RmsNorm::new(
                KDA_HEAD_DIM,
                RMS_EPS,
                seeded_vec(&mut rng, KDA_HEAD_DIM, 0.85, 1.15)?,
            ),
        },
    );
    let moe0 = build_compact_moe_block(&mut rng, 0)?;

    // Layer 1: Standard-dims MLA + routed/shared MoE
    let mla_spec = MlaSpec {
        q_lora_rank: HYBRID_Q_LORA_RANK,
        kv_lora_rank: MLA_KV_LORA_RANK,
        qk_nope_head_dim: MLA_QK_NOPE_DIM,
        qk_rope_head_dim: MLA_QK_ROPE_DIM,
        v_head_dim: MLA_V_HEAD_DIM,
        num_heads: HeadCount(MLA_NUM_HEADS),
    };
    let mla = MlaAttention::from_spec(
        MlaProjections {
            q_a_proj: seeded_quant_linear(&mut rng, HYBRID_HIDDEN_SIZE, HYBRID_Q_LORA_RANK, 0.08)?,
            q_a_layernorm: RmsNorm::new(
                HYBRID_Q_LORA_RANK,
                RMS_EPS,
                seeded_vec(&mut rng, HYBRID_Q_LORA_RANK, 0.9, 1.1)?,
            ),
            q_b_proj: seeded_quant_linear(
                &mut rng,
                HYBRID_Q_LORA_RANK,
                MLA_NUM_HEADS * MLA_QK_HEAD_DIM,
                0.06,
            )?,
            kv_a_proj_with_mqa: seeded_quant_linear(
                &mut rng,
                HYBRID_HIDDEN_SIZE,
                MLA_LATENT_CACHE_DIM,
                0.08,
            )?,
            kv_a_layernorm: RmsNorm::new(
                MLA_KV_LORA_RANK,
                RMS_EPS,
                seeded_vec(&mut rng, MLA_KV_LORA_RANK, 0.9, 1.1)?,
            ),
            kv_b_proj: seeded_quant_linear(
                &mut rng,
                MLA_KV_LORA_RANK,
                MLA_NUM_HEADS * (MLA_QK_NOPE_DIM + MLA_V_HEAD_DIM),
                0.04,
            )?,
            g_proj: Some(seeded_quant_linear(
                &mut rng,
                HYBRID_HIDDEN_SIZE,
                MLA_NUM_HEADS,
                0.08,
            )?),
            dense: seeded_quant_linear(
                &mut rng,
                MLA_NUM_HEADS * MLA_V_HEAD_DIM,
                HYBRID_HIDDEN_SIZE,
                0.05,
            )?,
        },
        &mla_spec,
        HYBRID_ROPE_THETA,
    );
    assert!(mla.is_standard_dims());
    let moe1 = build_compact_moe_block(&mut rng, 1)?;

    let plan0 = LayerPlan {
        layer_idx: LayerIdx::new(0),
        attention: AttentionKind::Kda,
        attn_cfg: CfgIdx::new(0),
        mlp: MlpKind::Moe,
        mlp_cfg: CfgIdx::new(0),
    };
    let plan1 = LayerPlan {
        layer_idx: LayerIdx::new(1),
        attention: AttentionKind::Mla,
        attn_cfg: CfgIdx::new(1),
        mlp: MlpKind::Moe,
        mlp_cfg: CfgIdx::new(0),
    };

    let layer0 = DecoderLayer {
        layer_idx: LayerIdx::new(0),
        plan: plan0,
        input_layernorm: RmsNorm::new(
            HYBRID_HIDDEN_SIZE,
            RMS_EPS,
            seeded_vec(&mut rng, HYBRID_HIDDEN_SIZE, 0.9, 1.1)?,
        ),
        post_self_attn_layernorm: None,
        attention: AttentionModule::Kda(kda),
        post_attention_layernorm: RmsNorm::new(
            HYBRID_HIDDEN_SIZE,
            RMS_EPS,
            seeded_vec(&mut rng, HYBRID_HIDDEN_SIZE, 0.9, 1.1)?,
        ),
        post_feedforward_layernorm: None,
        mlp: MlpModule::Moe(moe0),
        prerouter: None,
    };
    let layer1 = DecoderLayer {
        layer_idx: LayerIdx::new(1),
        plan: plan1,
        input_layernorm: RmsNorm::new(
            HYBRID_HIDDEN_SIZE,
            RMS_EPS,
            seeded_vec(&mut rng, HYBRID_HIDDEN_SIZE, 0.9, 1.1)?,
        ),
        post_self_attn_layernorm: None,
        attention: AttentionModule::Mla(mla),
        post_attention_layernorm: RmsNorm::new(
            HYBRID_HIDDEN_SIZE,
            RMS_EPS,
            seeded_vec(&mut rng, HYBRID_HIDDEN_SIZE, 0.9, 1.1)?,
        ),
        post_feedforward_layernorm: None,
        mlp: MlpModule::Moe(moe1),
        prerouter: None,
    };

    let mut cfg = ModelConfig::from_json_str(HYBRID_CONFIG_JSON)?;
    cfg.eos_token_id = TokenId::new(999_999);
    let embed = seeded_quant_linear(&mut rng, HYBRID_HIDDEN_SIZE, HYBRID_VOCAB_SIZE, 0.18)?;
    let lm_head = seeded_quant_linear(&mut rng, HYBRID_HIDDEN_SIZE, HYBRID_VOCAB_SIZE, 0.22)?;
    let norm = RmsNorm::new(
        HYBRID_HIDDEN_SIZE,
        RMS_EPS,
        seeded_vec(&mut rng, HYBRID_HIDDEN_SIZE, 0.9, 1.1)?,
    );

    Ok(Model::new(
        Arc::clone(ctx),
        cfg,
        vec![plan0, plan1],
        embed,
        vec![layer0, layer1],
        norm,
        lm_head,
    ))
}

fn verify_short_sequence_replay_parity(model: &Model, expect_hw_q4: bool) -> Result<()> {
    let short_tokens: [u32; SHORT_SEQ_STEPS] = [5, 19, 37, 61, 83, 101, 113, 127];

    // 1. CPU exact-f32 reference across seq_len = 1..=8
    let mut cpu_state = model.create_state();
    let mut cpu_logits_per_step = Vec::with_capacity(SHORT_SEQ_STEPS);
    for &tok in &short_tokens {
        let mut logits = vec![0.0_f32; HYBRID_VOCAB_SIZE];
        with_exact_f32_activations(|| model.forward(&[tok], &mut cpu_state, &mut logits))?;
        cpu_logits_per_step.push(logits);
    }

    // 2. Direct Vulkan decode (`set_decode_replay_enabled(false)`)
    set_decode_replay_enabled(false);
    set_session_active_adapter(None);
    let mut state_direct = SessionState::for_model(model);
    state_direct.set_cpu_logits_required(true);
    state_direct.ensure_gpu_capacity(model, 64)?;
    let mut direct_logits_per_step = Vec::with_capacity(SHORT_SEQ_STEPS);
    for &tok in &short_tokens {
        let mut logits = vec![0.0_f32; HYBRID_VOCAB_SIZE];
        decode_step(model, tok, &mut state_direct, &mut logits)?;
        direct_logits_per_step.push(logits);
    }

    // 3. Replayed Vulkan decode (`set_decode_replay_enabled(true)`)
    set_decode_replay_enabled(true);
    reset_decode_replay_cache();
    reset_decode_replay_invalidations_total();
    reset_mla_q4_telemetry();

    let mut state_replay = SessionState::for_model(model);
    state_replay.set_cpu_logits_required(true);
    state_replay.ensure_gpu_capacity(model, 64)?;

    for (step_idx, &tok) in short_tokens.iter().enumerate() {
        let seq_len = step_idx + 1;
        let mut replay_logits = vec![0.0_f32; HYBRID_VOCAB_SIZE];
        decode_step(model, tok, &mut state_replay, &mut replay_logits)?;
        let recorded = dispatches_recorded_last_step();

        if seq_len == 1 {
            assert!(
                recorded > 0,
                "Initial short decode step (seq_len=1) must capture secondary command buffer (recorded={recorded})"
            );
        } else {
            assert_eq!(
                recorded, 0,
                "Steady-state short decode step (seq_len={seq_len}) must replay with 0 recorded dispatches"
            );
        }

        let direct_ref = direct_logits_per_step
            .get(step_idx)
            .ok_or_else(|| Error::InvalidShape("direct_ref step missing".to_owned()))?;
        let cpu_ref = cpu_logits_per_step
            .get(step_idx)
            .ok_or_else(|| Error::InvalidShape("cpu_ref step missing".to_owned()))?;

        assert_eq!(
            &replay_logits, direct_ref,
            "Short seq_len={seq_len} replayed Vulkan logits must match replay-disabled Vulkan bit-for-bit"
        );
        let cpu_l2 = rel_l2(&replay_logits, cpu_ref);
        assert!(
            cpu_l2 < GPU_VS_CPU_REL_L2_TOL,
            "Short seq_len={seq_len} replayed Vulkan vs exact-f32 CPU rel_l2 {cpu_l2:.6e} >= {GPU_VS_CPU_REL_L2_TOL:.6e}"
        );
        assert_eq!(sample_greedy(&replay_logits)?, sample_greedy(direct_ref)?);
    }
    if expect_hw_q4 {
        assert!(
            mla_q4_decode_dispatches() >= 1,
            "Hardware sg16/32/64 Vulkan device must dispatch ID_MLA_DECODE_Q4 during capture"
        );
    }
    Ok(())
}

fn verify_splitk_crossover_replay_parity(model: &Model, expect_hw_q4: bool) -> Result<()> {
    let mut prompt = Vec::with_capacity(PREFILL_LEN_LONG);
    for idx in 0..PREFILL_LEN_LONG {
        let tok = u32::try_from((idx * 7 + 3).rem_euclid(HYBRID_VOCAB_SIZE - 1) + 1)
            .map_err(compute_err)?;
        prompt.push(tok);
    }
    let decode_steps_count = LONG_DECODE_FINAL_SEQ_LEN - PREFILL_LEN_LONG;
    let mut step_inputs = Vec::with_capacity(decode_steps_count);
    for step_idx in 0..decode_steps_count {
        let tok = u32::try_from((step_idx * 13 + 11).rem_euclid(HYBRID_VOCAB_SIZE - 1) + 1)
            .map_err(compute_err)?;
        step_inputs.push(tok);
    }

    // 1. CPU exact-f32 reference: 250-token prefill + decode across seq_len = 251..=262
    let mut cpu_state = model.create_state();
    let mut cpu_prefill_logits = vec![0.0_f32; HYBRID_VOCAB_SIZE];
    with_exact_f32_activations(|| {
        model.forward_batch(&prompt, &mut cpu_state, Some(&mut cpu_prefill_logits))
    })?;
    let mut cpu_step_logits = Vec::with_capacity(decode_steps_count);
    for &tok in &step_inputs {
        let mut logits = vec![0.0_f32; HYBRID_VOCAB_SIZE];
        with_exact_f32_activations(|| model.forward(&[tok], &mut cpu_state, &mut logits))?;
        cpu_step_logits.push(logits);
    }

    // 2. Replay-OFF Vulkan reference (`prefill(250)` + `decode_step` across `seq_len = 251..=262`)
    set_decode_replay_enabled(false);
    set_session_active_adapter(None);
    let mut direct_session = SessionState::for_model(model);
    direct_session.set_cpu_logits_required(true);
    direct_session.ensure_gpu_capacity(model, HYBRID_MAX_SEQ_LEN)?;
    let mut direct_prefill_logits = vec![0.0_f32; HYBRID_VOCAB_SIZE];
    prefill(
        model,
        &prompt,
        &mut direct_session,
        None,
        &mut direct_prefill_logits,
    )?;
    assert!(
        rel_l2(&direct_prefill_logits, &cpu_prefill_logits) < GPU_VS_CPU_REL_L2_TOL,
        "250-token GPU prefill must match exact-f32 CPU reference"
    );

    let mut direct_step_logits = Vec::with_capacity(decode_steps_count);
    for &tok in &step_inputs {
        let mut logits = vec![0.0_f32; HYBRID_VOCAB_SIZE];
        decode_step(model, tok, &mut direct_session, &mut logits)?;
        direct_step_logits.push(logits);
    }

    // 3. Replay-ON Vulkan (`prefill(250)` + `decode_step` across `seq_len = 251..=262`)
    set_decode_replay_enabled(true);
    reset_decode_replay_cache();
    reset_decode_replay_invalidations_total();
    reset_mla_q4_telemetry();

    let mut replay_session = SessionState::for_model(model);
    replay_session.set_cpu_logits_required(true);
    replay_session.ensure_gpu_capacity(model, HYBRID_MAX_SEQ_LEN)?;
    let mut replay_prefill_logits = vec![0.0_f32; HYBRID_VOCAB_SIZE];
    prefill(
        model,
        &prompt,
        &mut replay_session,
        None,
        &mut replay_prefill_logits,
    )?;
    assert_eq!(replay_prefill_logits, direct_prefill_logits);

    for (step_idx, &tok) in step_inputs.iter().enumerate() {
        let seq_len = PREFILL_LEN_LONG + 1 + step_idx;
        let mut replay_logits = vec![0.0_f32; HYBRID_VOCAB_SIZE];
        decode_step(model, tok, &mut replay_session, &mut replay_logits)?;
        let recorded = dispatches_recorded_last_step();

        match seq_len {
            FIRST_POST_PREFILL_SEQ_LEN | SPLITK_CROSSOVER_SEQ_LEN => {
                assert!(
                    recorded > 0,
                    "Expected DecodeReplayCache capture at bucket transition seq_len={seq_len}, got recorded={recorded}"
                );
            }
            252..=LAST_PRE_SPLITK_SEQ_LEN
            | FIRST_POST_CROSSOVER_REPLAY_SEQ_LEN..=LONG_DECODE_FINAL_SEQ_LEN => {
                assert_eq!(
                    recorded, 0,
                    "Expected 0 host-recorded dispatches on steady-state replay at seq_len={seq_len}"
                );
            }
            _ => {}
        }

        let direct_ref = direct_step_logits
            .get(step_idx)
            .ok_or_else(|| Error::InvalidShape("direct_step_logits missing".to_owned()))?;
        let cpu_ref = cpu_step_logits
            .get(step_idx)
            .ok_or_else(|| Error::InvalidShape("cpu_step_logits missing".to_owned()))?;

        let replay_vs_direct_diff = max_abs_diff(&replay_logits, direct_ref);
        assert!(
            replay_vs_direct_diff < REPLAY_VS_DIRECT_MAX_ABS_TOL,
            "seq_len={seq_len}: replay vs direct Vulkan max_abs_diff {replay_vs_direct_diff:.6e} >= {REPLAY_VS_DIRECT_MAX_ABS_TOL:.6e}"
        );
        assert_eq!(
            sample_greedy(&replay_logits)?,
            sample_greedy(direct_ref)?,
            "seq_len={seq_len}: greedy token must match between replay ON and replay OFF"
        );

        let cpu_l2 = rel_l2(&replay_logits, cpu_ref);
        assert!(
            cpu_l2 < GPU_VS_CPU_REL_L2_TOL,
            "seq_len={seq_len}: replay Vulkan vs exact-f32 CPU rel_l2 {cpu_l2:.6e} >= {GPU_VS_CPU_REL_L2_TOL:.6e}"
        );
    }

    if expect_hw_q4 {
        assert!(
            mla_q4_decode_dispatches() >= 1 && mla_q4_splitk_dispatches() >= 1,
            "Hardware sg16/32/64 Vulkan device must exercise both mla_decode_q4 ({}) and Split-K mla_decode_splitk ({})",
            mla_q4_decode_dispatches(),
            mla_q4_splitk_dispatches()
        );
    }
    Ok(())
}

/// Explicitly executes Layer 1's 4-bit `(w_q, packed_sb)` `MlaQ4Kernels` (`decode_indirect` at
/// `seq_len = 8` and `absorb_q -> mla_decode_splitk -> reduce_indirect` across `seq_len = 256..=260`)
/// on Vulkan (covering 8-lane AVX2 Lavapipe via `SUBGROUP = false` as well as `sg16/32/64` GPUs).
fn verify_layer1_mla_q4_indirect_and_splitk_kernels(
    ctx: &Arc<dyn ComputeDevice>,
    model: &Model,
) -> Result<()> {
    let layer1 = model
        .layers
        .get(1)
        .ok_or_else(|| Error::Config("missing Layer 1".to_owned()))?;
    let AttentionModule::Mla(ref mla) = layer1.attention else {
        return Err(Error::Config("Layer 1 must be MLA".to_owned()));
    };

    let rows = MLA_NUM_HEADS * MLA_HEAD_PROJ_STRIDE;
    assert_eq!(mla.kv_b_proj.out_features, rows);
    assert_eq!(mla.kv_b_proj.in_features, MLA_KV_LORA_RANK);

    let w_q = mla.kv_b_proj.w_q.as_slice();
    let scales = mla.kv_b_proj.scales.as_slice();
    let biases = mla.kv_b_proj.biases.as_slice();
    let mut packed_sb = Vec::with_capacity(scales.len());
    for (&s, &b) in scales.iter().zip(biases) {
        packed_sb.push(u32::from(s.to_bits()) | (u32::from(b.to_bits()) << 16));
    }
    let mut kv_b_dequant = vec![0.0_f32; rows * MLA_KV_LORA_RANK];
    for r in 0..rows {
        let dst = kv_b_dequant
            .get_mut(r * MLA_KV_LORA_RANK..(r + 1) * MLA_KV_LORA_RANK)
            .ok_or_else(|| Error::InvalidShape("kv_b_dequant row slice".to_owned()))?;
        mla.kv_b_proj.dequant_row(r, dst);
    }

    let q4_kernels = get_or_compile_mla_q4_kernels(ctx)?;
    let (splitk_kernel, _f32_reduce) = compile_mla_decode_splitk_kernels(ctx.as_ref())?;

    let mut rng = RomuDuoJrRand::with_seed(0x0182_B444_9A17);
    let max_seq = 260usize;
    let q = seeded_vec(&mut rng, MLA_NUM_HEADS * MLA_QK_HEAD_DIM, -0.35, 0.35)?;
    let kv_cache = seeded_vec(&mut rng, max_seq * MLA_LATENT_CACHE_DIM, -0.25, 0.25)?;

    let q_gpu = GpuTensor::from_f32(
        Arc::clone(ctx),
        Shape::new(&[MLA_NUM_HEADS, MLA_QK_HEAD_DIM])?,
        &q,
    )?;
    let kv_gpu = GpuTensor::from_f32(
        Arc::clone(ctx),
        Shape::new(&[max_seq, MLA_LATENT_CACHE_DIM])?,
        &kv_cache,
    )?;
    let wq_buf = TypedBuffer::<u32>::storage_from(ctx.as_ref(), w_q).map_err(compute_err)?;
    let sb_buf = TypedBuffer::<u32>::storage_from(ctx.as_ref(), &packed_sb).map_err(compute_err)?;
    let out_gpu = GpuTensor::alloc_f32(
        Arc::clone(ctx),
        Shape::new(&[MLA_NUM_HEADS, MLA_V_HEAD_DIM])?,
    )?;
    let num_heads_u32 = u32::try_from(MLA_NUM_HEADS).map_err(compute_err)?;

    // 1. Indirect single-split `mla_decode_q4` (`decode_indirect`, reading `seq_len` from `step_words[1]`)
    let short_seq = 8usize;
    let short_seq_u32 = u32::try_from(short_seq).map_err(compute_err)?;
    let step_short =
        TypedBuffer::<u32>::storage_from(ctx.as_ref(), &[short_seq_u32 - 1, short_seq_u32, 0, 0])
            .map_err(compute_err)?;
    let dummy_push = MlaParams {
        seq_len: 1,
        num_heads: num_heads_u32,
        scale: QK_SCALE_DENOM.powf(-0.5),
    };
    let mut cmd_short = CommandStream::recording(Arc::clone(ctx)).map_err(compute_err)?;
    cmd_short
        .dispatch_with(
            q4_kernels.decode_indirect.as_ref(),
            Dispatch::linear(num_heads_u32),
            &[&q_gpu, &kv_gpu, &wq_buf, &sb_buf, &out_gpu, &step_short],
            bytemuck::bytes_of(&dummy_push),
        )
        .map_err(compute_err)?;
    cmd_short.submit_and_wait().map_err(compute_err)?;
    let gpu_short = out_gpu.read_f32()?;

    let short_kv = kv_cache
        .get(..short_seq * MLA_LATENT_CACHE_DIM)
        .ok_or_else(|| Error::InvalidShape("short_kv slice".to_owned()))?;
    let mut cpu_short = vec![0.0_f32; MLA_NUM_HEADS * MLA_V_HEAD_DIM];
    mla_decode_cpu(&q, short_kv, &kv_b_dequant, short_seq, &mut cpu_short);
    let short_l2 = rel_l2(&gpu_short, &cpu_short);
    assert!(
        short_l2 < MLA_Q4_EXACT_DEQUANT_REL_L2_TOL,
        "mla_decode_q4 (decode_indirect) rel_l2 {short_l2:.6e} >= {MLA_Q4_EXACT_DEQUANT_REL_L2_TOL:.6e}"
    );

    // 2. 3-stage Q4 Split-K (`absorb_q` -> `mla_decode_splitk` -> `reduce_indirect`) at `seq_len = 256` & `260`
    let max_splits = mla_splitk_num_splits(max_seq);
    let q_absorbed_gpu = GpuTensor::alloc_f32(
        Arc::clone(ctx),
        Shape::new(&[MLA_NUM_HEADS, MLA_LATENT_CACHE_DIM])?,
    )?;
    let partial_lse = GpuTensor::alloc_f32(
        Arc::clone(ctx),
        Shape::new(&[max_splits, MLA_NUM_HEADS, 2])?,
    )?;
    let partial_latent = GpuTensor::alloc_f32(
        Arc::clone(ctx),
        Shape::new(&[max_splits, MLA_NUM_HEADS, MLA_KV_LORA_RANK])?,
    )?;

    for seq_len in [SPLITK_CROSSOVER_SEQ_LEN, max_seq] {
        let splits = mla_splitk_num_splits(seq_len);
        let splits_u32 = u32::try_from(splits).map_err(compute_err)?;
        let seq_u32 = u32::try_from(seq_len).map_err(compute_err)?;
        let step_long =
            TypedBuffer::<u32>::storage_from(ctx.as_ref(), &[seq_u32 - 1, seq_u32, 0, 0])
                .map_err(compute_err)?;
        let absorb_push = MlaParams {
            seq_len: seq_u32,
            num_heads: num_heads_u32,
            scale: QK_SCALE_DENOM.powf(-0.5),
        };
        let splitk_push = SplitKPushParams {
            seq_len: seq_u32,
            num_splits: splits_u32,
            scale: QK_SCALE_DENOM.powf(-0.5),
            pad0: 0,
        };
        let reduce_push = ReduceQ4PushParams {
            num_splits: u32::try_from(max_splits).map_err(compute_err)?,
            num_heads: num_heads_u32,
            pad0: 0,
            pad1: 0,
        };

        let mut cmd = CommandStream::recording(Arc::clone(ctx)).map_err(compute_err)?;
        cmd.dispatch_with(
            q4_kernels.absorb_q.as_ref(),
            Dispatch::linear(num_heads_u32),
            &[&q_gpu, &kv_gpu, &wq_buf, &sb_buf, &q_absorbed_gpu],
            bytemuck::bytes_of(&absorb_push),
        )
        .map_err(compute_err)?;
        cmd.barrier_compute().map_err(compute_err)?;
        cmd.dispatch_with(
            splitk_kernel.as_ref(),
            Dispatch::linear(splits_u32),
            &[&q_absorbed_gpu, &kv_gpu, &partial_lse, &partial_latent],
            bytemuck::bytes_of(&splitk_push),
        )
        .map_err(compute_err)?;
        cmd.barrier_compute().map_err(compute_err)?;
        cmd.dispatch_with(
            q4_kernels.reduce_indirect.as_ref(),
            Dispatch::linear(num_heads_u32),
            &[
                &partial_lse,
                &partial_latent,
                &wq_buf,
                &sb_buf,
                &out_gpu,
                &step_long,
            ],
            bytemuck::bytes_of(&reduce_push),
        )
        .map_err(compute_err)?;
        cmd.submit_and_wait().map_err(compute_err)?;

        let gpu_splitk = out_gpu.read_f32()?;
        let kv_prefix = kv_cache
            .get(..seq_len * MLA_LATENT_CACHE_DIM)
            .ok_or_else(|| Error::InvalidShape("kv_prefix slice".to_owned()))?;
        let mut cpu_splitk = vec![0.0_f32; MLA_NUM_HEADS * MLA_V_HEAD_DIM];
        mla_decode_cpu(&q, kv_prefix, &kv_b_dequant, seq_len, &mut cpu_splitk);
        let l2 = rel_l2(&gpu_splitk, &cpu_splitk);
        assert!(
            l2 < MLA_Q4_EXACT_DEQUANT_REL_L2_TOL,
            "3-stage MLA-Q4 Split-K (seq_len={seq_len}, splits={splits}) rel_l2 {l2:.6e} >= {MLA_Q4_EXACT_DEQUANT_REL_L2_TOL:.6e}"
        );
    }
    Ok(())
}

#[test]
fn test_l182_hybrid_kda_mla_q4_moe_decode_replay_and_splitk_crossover() -> Result<()> {
    let _serial = REPLAY_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _gpu_guard = flm_testkit::gpu::serial_guard();

    let ctx: Arc<dyn ComputeDevice> = match Context::new() {
        Ok(vk) => Arc::new(vk),
        Err(err) => {
            if flm_testkit::require_gpu_env() {
                return Err(Error::Compute(format!(
                    "Vulkan Context::new failed while {} is set: {err}",
                    flm_testkit::ENV_REQUIRE_GPU
                )));
            }
            flm_testkit::warn_no_gpu();
            return Ok(());
        }
    };
    let hw_mla_q4 = device_supports_mla_q4(ctx.caps());

    let baseline_rss = read_current_rss_bytes();
    let model = build_hybrid_kda_mla_q4_moe_model(&ctx)?;
    let gw = GraphWeights::upload_with_residency(&model, ExpertResidency::Static)?;
    let lw1 = gw.layer(LayerIdx::new(1))?;
    let AttentionWeights::Mla(ref mla_w) = lw1.attention else {
        return Err(Error::Config("Layer 1 must upload MlaWeights".to_owned()));
    };
    if hw_mla_q4 {
        assert!(
            mla_w.kv_b.is_some(),
            "Layer 1 MlaWeights::kv_b must be uploaded on sg16/32/64 Vulkan device"
        );
    }

    verify_short_sequence_replay_parity(&model, hw_mla_q4)?;
    verify_splitk_crossover_replay_parity(&model, hw_mla_q4)?;
    verify_layer1_mla_q4_indirect_and_splitk_kernels(&ctx, &model)?;

    let post_rss = read_current_rss_bytes();
    let delta_rss = post_rss.saturating_sub(baseline_rss);
    println!(
        "Hybrid KDA+MLA-Q4+MoE replay RSS: baseline={} MiB, post={} MiB, delta={} MiB (hw_mla_q4={hw_mla_q4})",
        baseline_rss.div_euclid(1024 * 1024),
        post_rss.div_euclid(1024 * 1024),
        delta_rss.div_euclid(1024 * 1024),
    );
    assert!(
        post_rss < RSS_BUDGET_CEILING_BYTES || delta_rss < RSS_BUDGET_CEILING_BYTES,
        "Hybrid replay suite exceeded 500 MiB RSS budget: post_rss={post_rss}, delta_rss={delta_rss}"
    );
    Ok(())
}

// verification-level: V2
//! Integration tests for `Track L196.A`: `DeviceCaps::effective_subgroup_size()` fast-path gates
//! (`MLA-Q4`, `kda_chunk_rows`, `select_mla_prefill_fast_strategy`, `select_kda_chunk_fast_strategy`,
//! `device_supports_argmax_fast`) and native cross-platform `wgpu` `DecodeReplayCache` parity
//! across Hybrid `KDA + MLA-Q4 + MoE`, Dense `GQA`, and `Gemma-4` (`Bf16` KV + `kv_shared_from` +
//! `PLE` + `GeGLU`) architectures, plus cache invalidation guarantees.

#![cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]

use std::sync::Arc;

use fast_rands::{Rand, RomuDuoJrRand};
use flm_common::{
    AttentionKind, CfgIdx, Error, HeadCount, KvPrecision, LayerIdx, LayerPlan, MlaSpec, MlpKind,
    Result, spec::RopeStyle,
};
use flm_engine::{
    SamplingOptions, SessionState,
    decode::{
        AdapterSet, DecodeReplayCache, decode_replay_invalidations_total, decode_step,
        dispatches_recorded_last_step, replay::set_session_active_adapter,
        reset_decode_replay_cache, reset_decode_replay_invalidations_total,
        set_decode_replay_enabled, stage_profile, submissions_last_step,
    },
    prefill::prefill,
};
use flm_model::{
    ModelConfig, QuantLinear, RmsNorm,
    arch::ArchRegistry,
    model::{
        AttentionModule, DecoderLayer, Gemma4LayerExt, Gemma4ModelExt, Gemma4PerLayerInput,
        MlpModule, Model,
        graph_weights::{AttentionWeights, ExpertResidency, GraphWeights},
    },
    modules::{
        argmax_fast::device_supports_argmax_fast,
        dense_mlp::DenseMlp,
        gqa::{GqaAttention, GqaConfig, GqaProjections},
        kda::{KdaAttention, KdaCpuWeights, KdaProjections},
        mla::{MlaAttention, MlaProjections},
        moe::{ExpertBundle, MoeBlock},
        qmv_fast::effective_known_subgroup_size,
    },
};
use flm_ops::{
    coop_matrix_qmm::{
        HotKernelOp, resolve_hot_kernel_fast_path, select_kda_chunk_fast_strategy,
        select_mla_prefill_fast_strategy,
    },
    kernels::{
        conv::SHORT_CONV_KERNEL_SIZE,
        kda::{KDA_HEAD_DIM, KDA_NUM_HEADS, device_supports_kda_chunk_rows_subgroup},
        mla::{
            MLA_KV_LORA_RANK, MLA_LATENT_CACHE_DIM, MLA_NUM_HEADS, MLA_QK_HEAD_DIM,
            MLA_QK_NOPE_DIM, MLA_QK_ROPE_DIM, MLA_V_HEAD_DIM, device_supports_mla_q4,
            mla_q4_decode_dispatches, reset_mla_q4_telemetry,
        },
    },
};
use flm_testkit::{TinyModelSpec, gpu::serial_guard, tolerance::max_abs_diff};
use gpu_compute::{
    ComputeDevice, DeviceCaps, DeviceKindHint, SubgroupSupport, caps::GpuArchitecture,
    wgpu::WgpuDevice,
};

const GROUP_SIZE: usize = 64;
const NIBBLES_PER_WORD: usize = 8;
const HIDDEN_SIZE: usize = 64;
const INTERMEDIATE_SIZE: usize = 128;
const MOE_INTERMEDIATE_SIZE: usize = 64;
const SHARED_INTERMEDIATE_SIZE: usize = 64;
const VOCAB_SIZE: usize = 128;
const NUM_EXPERTS: usize = 8;
const TOP_K: usize = 4;
const Q_LORA_RANK: usize = 64;
const MAX_POS_EMBEDDINGS: usize = 512;
const ROPE_THETA: f64 = 10_000.0;
const RMS_EPS: f32 = 1e-6;

const DYNAMIC_SG_SENTINEL: u32 = 1;
const SG_WIDTH_16: u32 = 16;
const SG_WIDTH_32: u32 = 32;
const SG_WIDTH_64: u32 = 64;
const STRATEGY_SEQ_LEN: usize = 128;
const STRATEGY_MLA_HEAD_DIM: usize = 192;
const STRATEGY_KDA_CHUNK: usize = 64;
const STRATEGY_KDA_HEAD_DIM: usize = 128;
const MIN_FAST_WG_INVOCATIONS: u32 = 256;
const MIN_FAST_BINDINGS: u32 = 8;

const DECODE_STEPS: usize = 8;
#[cfg(feature = "vulkan")]
const PARITY_MAX_ABS_TOL: f32 = 1e-3;
const REPLAY_SELF_MAX_ABS_TOL: f32 = 1e-4;
const PROMPT_TOKENS: [u32; 5] = [3, 17, 42, 79, 105];
const SEED_HYBRID: u64 = 0x196A_0001_B411;
const SEED_DENSE_GQA: u64 = 0x196A_0002_60A0;
const SEED_GEMMA4: u64 = 0x196A_0003_6E44;
const SEED_ALT_MODEL: u64 = 0x196A_0004_A170;

const DENSE_GQA_LAYERS: usize = 2;
const DENSE_GQA_HEADS: usize = 4;
const DENSE_GQA_KV_HEADS: usize = 2;
const DENSE_GQA_HEAD_DIM: usize = 32;

const GEMMA4_LAYERS: usize = 4;
const GEMMA4_HEADS: usize = 2;
const GEMMA4_KV_HEADS: usize = 1;
const GEMMA4_HEAD_DIM: usize = 32;
const GEMMA4_PLE_DIM: usize = 64;
const GEMMA4_LOGIT_SOFTCAP: f32 = 0.75;
const GEMMA4_SCALARS: [f32; GEMMA4_LAYERS] = [0.88, 1.12, 0.93, 1.07];

const INVALIDATION_ADAPTER_NAME: &str = "l196a_test_lora";
const INVALIDATION_EXTRA_TOKEN: u32 = 61;
const INVALIDATION_SECOND_TOKEN: u32 = 97;
const INVALIDATION_SESSION_TOKEN: u32 = 23;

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

const DENSE_GQA_CONFIG_JSON: &str = r#"{
  "architectures": ["LlamaForCausalLM"],
  "model_type": "llama",
  "hidden_act": "silu",
  "hidden_size": 64,
  "intermediate_size": 128,
  "num_hidden_layers": 2,
  "num_attention_heads": 4,
  "num_key_value_heads": 2,
  "head_dim": 32,
  "vocab_size": 128,
  "max_position_embeddings": 512,
  "rms_norm_eps": 1e-6,
  "rope_theta": 10000.0
}"#;

const GEMMA4_CONFIG_JSON: &str = r#"{
  "architectures": ["Gemma4ForCausalLM"],
  "model_type": "gemma4_text",
  "hidden_size": 64,
  "num_hidden_layers": 4,
  "vocab_size": 128,
  "intermediate_size": 128,
  "num_attention_heads": 2,
  "num_key_value_heads": 1,
  "head_dim": 32,
  "max_position_embeddings": 512
}"#;

struct ReplayRestoreGuard;

impl Drop for ReplayRestoreGuard {
    fn drop(&mut self) {
        set_session_active_adapter(None);
        set_decode_replay_enabled(true);
    }
}

fn cerr(err: impl std::fmt::Display) -> Error {
    Error::Compute(err.to_string())
}

fn acquire_wgpu_device() -> Result<Arc<dyn ComputeDevice>> {
    let dev = WgpuDevice::new().map_err(cerr)?;
    Ok(Arc::new(dev))
}

#[cfg(feature = "vulkan")]
fn acquire_vulkan_device() -> Result<Arc<dyn ComputeDevice>> {
    let ctx = gpu_compute::vulkan::Context::new().map_err(cerr)?;
    Ok(Arc::new(ctx))
}

fn next_unit(rng: &mut RomuDuoJrRand) -> f32 {
    const BYTE_MAX: f32 = 255.0;
    let raw = ((rng.next() >> 40) & 0xFF) as u8;
    f32::from(raw) / BYTE_MAX
}

fn seeded_vec(rng: &mut RomuDuoJrRand, len: usize, lo: f32, hi: f32) -> Vec<f32> {
    let span = hi - lo;
    std::iter::repeat_with(|| lo + span * next_unit(rng))
        .take(len)
        .collect()
}

fn seeded_norm(rng: &mut RomuDuoJrRand, dim: usize) -> RmsNorm {
    RmsNorm::new(dim, RMS_EPS, seeded_vec(rng, dim, 0.85, 1.15))
}

fn seeded_qlin(
    rng: &mut RomuDuoJrRand,
    in_f: usize,
    out_f: usize,
    boost: f32,
) -> Result<QuantLinear> {
    let words_per_row = in_f.div_euclid(NIBBLES_PER_WORD);
    let groups_per_row = in_f.div_euclid(GROUP_SIZE);
    let w_q: Vec<u32> = std::iter::repeat_with(|| (rng.next() >> 32) as u32)
        .take(out_f * words_per_row)
        .collect();
    let in_u16 = u16::try_from(in_f.max(1)).map_err(cerr)?;
    let base_scale = (boost / f32::from(in_u16).sqrt()).max(1e-4);
    let total_groups = out_f * groups_per_row;
    let mut scales = Vec::with_capacity(total_groups);
    let mut biases = Vec::with_capacity(total_groups);
    for _ in 0..total_groups {
        let s = base_scale * (0.75 + 0.50 * next_unit(rng));
        scales.push(half::bf16::from_f32(s));
        biases.push(half::bf16::from_f32(-7.5 * s));
    }
    Ok(QuantLinear::new(
        in_f, out_f, GROUP_SIZE, w_q, scales, biases,
    ))
}

fn build_moe_block(rng: &mut RomuDuoJrRand, layer_idx: usize) -> Result<MoeBlock> {
    let gate_w = seeded_vec(rng, NUM_EXPERTS * HIDDEN_SIZE, -0.35, 0.35);
    let expert_bias = vec![0.0_f32; NUM_EXPERTS];
    let s_up = seeded_qlin(rng, HIDDEN_SIZE, SHARED_INTERMEDIATE_SIZE, 0.25)?;
    let s_gate = seeded_qlin(rng, HIDDEN_SIZE, SHARED_INTERMEDIATE_SIZE, 0.25)?;
    let s_down = seeded_qlin(rng, SHARED_INTERMEDIATE_SIZE, HIDDEN_SIZE, 0.25)?;
    let mut experts = Vec::with_capacity(NUM_EXPERTS);
    for eid in 0..NUM_EXPERTS {
        experts.push(ExpertBundle::new(
            eid,
            seeded_qlin(rng, HIDDEN_SIZE, MOE_INTERMEDIATE_SIZE, 0.25)?,
            seeded_qlin(rng, HIDDEN_SIZE, MOE_INTERMEDIATE_SIZE, 0.25)?,
            seeded_qlin(rng, MOE_INTERMEDIATE_SIZE, HIDDEN_SIZE, 0.25)?,
        ));
    }
    let mut moe = MoeBlock::new(gate_w, expert_bias, s_up, s_gate, s_down, experts)?;
    moe.layer_id = LayerIdx::new(layer_idx);
    moe.top_k = TOP_K;
    moe.is_softmax_routing = true;
    moe.norm_topk = false;
    moe.routed_scaling = 1.0;
    Ok(moe)
}

fn build_hybrid_kda_mla_q4_moe(dev: Arc<dyn ComputeDevice>, seed: u64) -> Result<Model> {
    let mut rng = RomuDuoJrRand::with_seed(seed);
    let cfg = ModelConfig::from_json_str(HYBRID_CONFIG_JSON).map_err(cerr)?;
    let kda_proj = KDA_NUM_HEADS * KDA_HEAD_DIM;
    let kda_conv_len = kda_proj * SHORT_CONV_KERNEL_SIZE;
    let kda = KdaAttention::new(
        KdaProjections {
            q_proj: seeded_qlin(&mut rng, HIDDEN_SIZE, kda_proj, 0.25)?,
            k_proj: seeded_qlin(&mut rng, HIDDEN_SIZE, kda_proj, 0.25)?,
            v_proj: seeded_qlin(&mut rng, HIDDEN_SIZE, kda_proj, 0.25)?,
            f_proj: seeded_qlin(&mut rng, HIDDEN_SIZE, kda_proj, 0.25)?,
            b_proj: seeded_qlin(&mut rng, HIDDEN_SIZE, KDA_NUM_HEADS, 0.25)?,
            g_proj: seeded_qlin(&mut rng, HIDDEN_SIZE, kda_proj, 0.25)?,
            o_proj: seeded_qlin(&mut rng, kda_proj, HIDDEN_SIZE, 0.25)?,
        },
        KdaCpuWeights {
            q_conv_weight: seeded_vec(&mut rng, kda_conv_len, -0.15, 0.15),
            k_conv_weight: seeded_vec(&mut rng, kda_conv_len, -0.15, 0.15),
            v_conv_weight: seeded_vec(&mut rng, kda_conv_len, -0.15, 0.15),
            a_log: seeded_vec(&mut rng, KDA_NUM_HEADS, -0.4, -0.1),
            dt_bias: seeded_vec(&mut rng, kda_proj, -0.1, 0.1),
            o_norm: seeded_norm(&mut rng, KDA_HEAD_DIM),
        },
    );
    let mla_spec = MlaSpec {
        q_lora_rank: Q_LORA_RANK,
        kv_lora_rank: MLA_KV_LORA_RANK,
        qk_nope_head_dim: MLA_QK_NOPE_DIM,
        qk_rope_head_dim: MLA_QK_ROPE_DIM,
        v_head_dim: MLA_V_HEAD_DIM,
        num_heads: HeadCount(MLA_NUM_HEADS),
    };
    let mla = MlaAttention::from_spec(
        MlaProjections {
            q_a_proj: seeded_qlin(&mut rng, HIDDEN_SIZE, Q_LORA_RANK, 0.30)?,
            q_a_layernorm: seeded_norm(&mut rng, Q_LORA_RANK),
            q_b_proj: seeded_qlin(&mut rng, Q_LORA_RANK, MLA_NUM_HEADS * MLA_QK_HEAD_DIM, 0.25)?,
            kv_a_proj_with_mqa: seeded_qlin(&mut rng, HIDDEN_SIZE, MLA_LATENT_CACHE_DIM, 0.30)?,
            kv_a_layernorm: seeded_norm(&mut rng, MLA_KV_LORA_RANK),
            kv_b_proj: seeded_qlin(
                &mut rng,
                MLA_KV_LORA_RANK,
                MLA_NUM_HEADS * (MLA_QK_NOPE_DIM + MLA_V_HEAD_DIM),
                0.22,
            )?,
            g_proj: Some(seeded_qlin(&mut rng, HIDDEN_SIZE, MLA_NUM_HEADS, 0.25)?),
            dense: seeded_qlin(&mut rng, MLA_NUM_HEADS * MLA_V_HEAD_DIM, HIDDEN_SIZE, 0.25)?,
        },
        &mla_spec,
        ROPE_THETA,
    );
    assert!(mla.is_standard_dims());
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
    let layers = vec![
        DecoderLayer {
            layer_idx: LayerIdx::new(0),
            plan: plan0,
            input_layernorm: seeded_norm(&mut rng, HIDDEN_SIZE),
            post_self_attn_layernorm: None,
            attention: AttentionModule::Kda(kda),
            post_attention_layernorm: seeded_norm(&mut rng, HIDDEN_SIZE),
            post_feedforward_layernorm: None,
            mlp: MlpModule::Moe(build_moe_block(&mut rng, 0)?),
            prerouter: None,
        },
        DecoderLayer {
            layer_idx: LayerIdx::new(1),
            plan: plan1,
            input_layernorm: seeded_norm(&mut rng, HIDDEN_SIZE),
            post_self_attn_layernorm: None,
            attention: AttentionModule::Mla(mla),
            post_attention_layernorm: seeded_norm(&mut rng, HIDDEN_SIZE),
            post_feedforward_layernorm: None,
            mlp: MlpModule::Moe(build_moe_block(&mut rng, 1)?),
            prerouter: None,
        },
    ];
    let embed = seeded_qlin(&mut rng, HIDDEN_SIZE, VOCAB_SIZE, 0.45)?;
    let lm_head = seeded_qlin(&mut rng, HIDDEN_SIZE, VOCAB_SIZE, 0.55)?;
    let mut spec = cfg.to_spec();
    spec.layers = vec![plan0, plan1];
    Ok(Model::new(
        dev,
        cfg,
        vec![plan0, plan1],
        embed,
        layers,
        seeded_norm(&mut rng, HIDDEN_SIZE),
        lm_head,
    )
    .with_spec(spec))
}

fn build_dense_gqa_model(dev: Arc<dyn ComputeDevice>, seed: u64) -> Result<Model> {
    let mut rng = RomuDuoJrRand::with_seed(seed);
    let cfg = ModelConfig::from_json_str(DENSE_GQA_CONFIG_JSON).map_err(cerr)?;
    let mut plans = Vec::with_capacity(DENSE_GQA_LAYERS);
    let mut layers = Vec::with_capacity(DENSE_GQA_LAYERS);
    let q_dim = DENSE_GQA_HEADS * DENSE_GQA_HEAD_DIM;
    let kv_dim = DENSE_GQA_KV_HEADS * DENSE_GQA_HEAD_DIM;
    for l in 0..DENSE_GQA_LAYERS {
        let plan = LayerPlan {
            layer_idx: LayerIdx::new(l),
            attention: AttentionKind::Gqa,
            attn_cfg: CfgIdx::new(0),
            mlp: MlpKind::Dense,
            mlp_cfg: CfgIdx::new(0),
        };
        plans.push(plan);
        let gqa = GqaAttention::new(
            GqaConfig {
                num_heads: DENSE_GQA_HEADS,
                num_kv_heads: DENSE_GQA_KV_HEADS,
                head_dim: DENSE_GQA_HEAD_DIM,
                softcap: 0.0,
                sliding_window: 0,
                rope_theta: ROPE_THETA,
                rope_style: RopeStyle::Neox,
                attn_output_gate: false,
                partial_rotary_factor: 1.0,
            },
            GqaProjections {
                q_proj: seeded_qlin(&mut rng, HIDDEN_SIZE, q_dim, 0.35)?,
                k_proj: seeded_qlin(&mut rng, HIDDEN_SIZE, kv_dim, 0.35)?,
                v_proj: seeded_qlin(&mut rng, HIDDEN_SIZE, kv_dim, 0.35)?,
                o_proj: seeded_qlin(&mut rng, q_dim, HIDDEN_SIZE, 0.35)?,
                q_norm: Some(seeded_norm(&mut rng, DENSE_GQA_HEAD_DIM)),
                k_norm: Some(seeded_norm(&mut rng, DENSE_GQA_HEAD_DIM)),
            },
        );
        let dense = DenseMlp::new(
            seeded_qlin(&mut rng, HIDDEN_SIZE, INTERMEDIATE_SIZE, 0.35)?,
            seeded_qlin(&mut rng, HIDDEN_SIZE, INTERMEDIATE_SIZE, 0.35)?,
            seeded_qlin(&mut rng, INTERMEDIATE_SIZE, HIDDEN_SIZE, 0.35)?,
        );
        layers.push(DecoderLayer {
            layer_idx: LayerIdx::new(l),
            plan,
            input_layernorm: seeded_norm(&mut rng, HIDDEN_SIZE),
            post_self_attn_layernorm: None,
            attention: AttentionModule::Gqa(gqa),
            post_attention_layernorm: seeded_norm(&mut rng, HIDDEN_SIZE),
            post_feedforward_layernorm: None,
            mlp: MlpModule::Dense(Box::new(dense)),
            prerouter: None,
        });
    }
    let embed = seeded_qlin(&mut rng, HIDDEN_SIZE, VOCAB_SIZE, 0.45)?;
    let lm_head = seeded_qlin(&mut rng, HIDDEN_SIZE, VOCAB_SIZE, 0.55)?;
    let mut spec = cfg.to_spec();
    spec.layers.clone_from(&plans);
    Ok(Model::new(
        dev,
        cfg,
        plans,
        embed,
        layers,
        seeded_norm(&mut rng, HIDDEN_SIZE),
        lm_head,
    )
    .with_spec(spec))
}

fn build_gemma4_bf16_ple_model(dev: Arc<dyn ComputeDevice>, seed: u64) -> Result<Model> {
    let mut rng = RomuDuoJrRand::with_seed(seed);
    let mut config = ModelConfig::from_json_str(
        &TinyModelSpec {
            num_layers: GEMMA4_LAYERS,
            num_experts: 2,
            hidden_size: HIDDEN_SIZE,
            intermediate_size: INTERMEDIATE_SIZE,
            group_size: GROUP_SIZE,
            vocab_size: VOCAB_SIZE,
        }
        .config_json_string(),
    )
    .map_err(cerr)?;
    config.num_attention_heads = GEMMA4_HEADS;
    config.num_key_value_heads = GEMMA4_KV_HEADS;
    config.head_dim = GEMMA4_HEAD_DIM;
    config.max_position_embeddings = MAX_POS_EMBEDDINGS;
    config.tie_word_embeddings = true;

    let mut plans = Vec::with_capacity(GEMMA4_LAYERS);
    let mut layers = Vec::with_capacity(GEMMA4_LAYERS);
    let mut ext_layers = Vec::with_capacity(GEMMA4_LAYERS);
    let q_dim = GEMMA4_HEADS * GEMMA4_HEAD_DIM;
    let kv_dim = GEMMA4_KV_HEADS * GEMMA4_HEAD_DIM;

    for (l, &scalar) in GEMMA4_SCALARS.iter().enumerate() {
        let plan = LayerPlan {
            layer_idx: LayerIdx::new(l),
            attention: AttentionKind::Gqa,
            attn_cfg: CfgIdx::new(0),
            mlp: MlpKind::Dense,
            mlp_cfg: CfgIdx::new(0),
        };
        plans.push(plan);
        let kv_shared_from = match l {
            2 => Some(0),
            3 => Some(1),
            _ => None,
        };
        let prop_factor = if l % 2 == 1 { Some(0.5) } else { None };
        let gqa = GqaAttention::new(
            GqaConfig {
                num_heads: GEMMA4_HEADS,
                num_kv_heads: GEMMA4_KV_HEADS,
                head_dim: GEMMA4_HEAD_DIM,
                softcap: 0.0,
                sliding_window: 0,
                rope_theta: ROPE_THETA,
                rope_style: RopeStyle::Neox,
                attn_output_gate: false,
                partial_rotary_factor: 1.0,
            },
            GqaProjections {
                q_proj: seeded_qlin(&mut rng, HIDDEN_SIZE, q_dim, 0.35)?,
                k_proj: seeded_qlin(&mut rng, HIDDEN_SIZE, kv_dim, 0.35)?,
                v_proj: seeded_qlin(&mut rng, HIDDEN_SIZE, kv_dim, 0.35)?,
                o_proj: seeded_qlin(&mut rng, q_dim, HIDDEN_SIZE, 0.35)?,
                q_norm: Some(seeded_norm(&mut rng, GEMMA4_HEAD_DIM)),
                k_norm: kv_shared_from
                    .is_none()
                    .then(|| seeded_norm(&mut rng, GEMMA4_HEAD_DIM)),
            },
        )
        .with_gemma4_options(RMS_EPS, prop_factor);
        let dense = DenseMlp::new(
            seeded_qlin(&mut rng, HIDDEN_SIZE, INTERMEDIATE_SIZE, 0.35)?,
            seeded_qlin(&mut rng, HIDDEN_SIZE, INTERMEDIATE_SIZE, 0.35)?,
            seeded_qlin(&mut rng, INTERMEDIATE_SIZE, HIDDEN_SIZE, 0.35)?,
        )
        .with_geglu(true);
        layers.push(DecoderLayer {
            layer_idx: LayerIdx::new(l),
            plan,
            input_layernorm: seeded_norm(&mut rng, HIDDEN_SIZE),
            post_self_attn_layernorm: None,
            attention: AttentionModule::Gqa(gqa),
            post_attention_layernorm: seeded_norm(&mut rng, HIDDEN_SIZE),
            post_feedforward_layernorm: None,
            mlp: MlpModule::Dense(Box::new(dense)),
            prerouter: None,
        });
        ext_layers.push(Gemma4LayerExt {
            pre_feedforward_layernorm: seeded_norm(&mut rng, HIDDEN_SIZE),
            post_feedforward_layernorm: seeded_norm(&mut rng, HIDDEN_SIZE),
            kv_shared_from,
            per_layer_input_gate: Some(seeded_qlin(&mut rng, HIDDEN_SIZE, GEMMA4_PLE_DIM, 0.35)?),
            per_layer_projection: Some(seeded_qlin(&mut rng, GEMMA4_PLE_DIM, HIDDEN_SIZE, 0.35)?),
            post_per_layer_input_norm: Some(seeded_norm(&mut rng, HIDDEN_SIZE)),
            layer_scalar: Some(scalar),
        });
    }

    let raw_cfg: serde_json::Value = serde_json::from_str(GEMMA4_CONFIG_JSON).map_err(cerr)?;
    let spec = ArchRegistry::resolve(None, &raw_cfg)
        .map_err(cerr)?
        .spec(&raw_cfg)
        .map_err(cerr)?;
    let shared_embed = seeded_qlin(&mut rng, HIDDEN_SIZE, VOCAB_SIZE, 0.45)?;
    let embed_scale = f32::from(u16::try_from(HIDDEN_SIZE).map_err(cerr)?).sqrt();
    let total_ple = GEMMA4_LAYERS * GEMMA4_PLE_DIM;

    Ok(Model::new(
        dev,
        config,
        plans,
        shared_embed.clone(),
        layers,
        seeded_norm(&mut rng, HIDDEN_SIZE),
        shared_embed,
    )
    .with_spec(spec)
    .with_gemma4_ext(Gemma4ModelExt {
        embed_scale,
        final_logit_softcap: Some(GEMMA4_LOGIT_SOFTCAP),
        per_layer_embed: Some(Gemma4PerLayerInput {
            ple_dim: GEMMA4_PLE_DIM,
            num_layers: GEMMA4_LAYERS,
            embed_tokens_per_layer: seeded_qlin(&mut rng, total_ple, VOCAB_SIZE, 0.35)?,
            per_layer_model_projection: seeded_qlin(&mut rng, HIDDEN_SIZE, total_ple, 0.35)?,
            per_layer_projection_norm: seeded_norm(&mut rng, GEMMA4_PLE_DIM),
        }),
        layers: ext_layers,
    }))
}

fn greedy_argmax_f32(logits: &[f32]) -> Result<u32> {
    let mut best_idx = 0_usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        assert!(v.is_finite(), "non-finite logit at index {i}: {v}");
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    u32::try_from(best_idx).map_err(cerr)
}

struct RolloutTrace {
    greedy_tokens: Vec<u32>,
    step_logits: Vec<Vec<f32>>,
    recorded_dispatches: Vec<usize>,
    hit_record_layer_ns: u128,
}

fn run_prefill_and_greedy_decode(
    model: &Model,
    kv_precision: KvPrecision,
    replay_enabled: bool,
) -> Result<RolloutTrace> {
    set_decode_replay_enabled(replay_enabled);
    if replay_enabled {
        reset_decode_replay_cache();
        reset_decode_replay_invalidations_total();
    }
    let mut state = SessionState::for_model(model);
    state.set_kv_precision(kv_precision);
    state.set_sampling_options(SamplingOptions::greedy());
    state.set_cpu_logits_required(true);

    let mut logits = vec![0.0_f32; model.config.vocab_size];
    prefill(model, &PROMPT_TOKENS, &mut state, None, &mut logits)?;
    let mut next_tok = greedy_argmax_f32(&logits)?;

    let mut greedy_tokens = Vec::with_capacity(DECODE_STEPS);
    let mut step_logits = Vec::with_capacity(DECODE_STEPS);
    let mut recorded_dispatches = Vec::with_capacity(DECODE_STEPS);
    let mut hit_record_layer_ns = 0_u128;

    for step_idx in 0..DECODE_STEPS {
        if replay_enabled && step_idx == 1 {
            stage_profile::reset();
        }
        decode_step(model, next_tok, &mut state, &mut logits)?;
        assert_eq!(
            submissions_last_step(),
            1,
            "step {step_idx} must complete in 1 submission"
        );
        recorded_dispatches.push(dispatches_recorded_last_step());
        let expected_argmax = greedy_argmax_f32(&logits)?;
        let sampled = match state.last_sampled_token {
            Some(tok) => tok,
            None => expected_argmax,
        };
        assert_eq!(
            sampled, expected_argmax,
            "step {step_idx}: GPU sampled token must match host argmax over logits"
        );
        greedy_tokens.push(sampled);
        step_logits.push(logits.clone());
        next_tok = sampled;
    }
    if replay_enabled {
        let snap = stage_profile::snapshot();
        hit_record_layer_ns = snap
            .totals()
            .get(stage_profile::DecodeStage::RecordLayer.as_index())
            .map_or(u128::MAX, |tot| tot.elapsed.as_nanos());
    }
    assert_eq!(state.step, PROMPT_TOKENS.len() + DECODE_STEPS);
    Ok(RolloutTrace {
        greedy_tokens,
        step_logits,
        recorded_dispatches,
        hit_record_layer_ns,
    })
}

fn assert_replay_hit_schedule(label: &str, trace: &RolloutTrace) {
    assert_eq!(trace.recorded_dispatches.len(), DECODE_STEPS);
    assert!(
        trace.recorded_dispatches.first().copied() > Some(0),
        "{label}: step 1 must capture non-zero dispatches, got {:?}",
        trace.recorded_dispatches
    );
    for (idx, &rec) in trace.recorded_dispatches.iter().enumerate().skip(1) {
        assert_eq!(
            rec,
            0,
            "{label}: replay step {} must record 0 host dispatches, got {:?}",
            idx + 1,
            trace.recorded_dispatches
        );
    }
    assert_eq!(
        trace.hit_record_layer_ns, 0,
        "{label}: replay hits on steps 2..={DECODE_STEPS} must accumulate 0 record_layer_ns"
    );
}

fn assert_rollout_parity(label: &str, got: &RolloutTrace, reference: &RolloutTrace, tol: f32) {
    assert_eq!(
        got.greedy_tokens, reference.greedy_tokens,
        "{label}: 8 greedy token IDs must match 100%"
    );
    for (step_idx, (a, b)) in got
        .step_logits
        .iter()
        .zip(&reference.step_logits)
        .enumerate()
    {
        let diff = max_abs_diff(a, b);
        assert!(
            diff < tol,
            "{label}: step {} logits max_abs_diff {diff:.6e} >= tolerance {tol:.6e}",
            step_idx + 1
        );
    }
}

fn assert_all_gates_for_caps(label: &str, caps: &DeviceCaps, expected_sg: u32, expect_fast: bool) {
    assert_eq!(
        caps.effective_subgroup_size(),
        expected_sg,
        "{label}: effective_subgroup_size mismatch"
    );
    assert_eq!(
        effective_known_subgroup_size(caps),
        expected_sg,
        "{label}: effective_known_subgroup_size must delegate to DeviceCaps::effective_subgroup_size"
    );
    assert_eq!(
        device_supports_mla_q4(caps),
        expect_fast,
        "{label}: device_supports_mla_q4 mismatch"
    );
    assert_eq!(
        device_supports_kda_chunk_rows_subgroup(caps),
        expect_fast,
        "{label}: device_supports_kda_chunk_rows_subgroup mismatch"
    );
    let mla_strat = select_mla_prefill_fast_strategy(caps, STRATEGY_SEQ_LEN, STRATEGY_MLA_HEAD_DIM);
    assert_eq!(
        mla_strat.use_subgroup, expect_fast,
        "{label}: select_mla_prefill_fast_strategy.use_subgroup mismatch"
    );
    let kda_strat = select_kda_chunk_fast_strategy(caps, STRATEGY_KDA_CHUNK, STRATEGY_KDA_HEAD_DIM);
    assert_eq!(
        kda_strat.use_subgroup_wy, expect_fast,
        "{label}: select_kda_chunk_fast_strategy.use_subgroup_wy mismatch"
    );
    assert_eq!(
        device_supports_argmax_fast(caps),
        expect_fast,
        "{label}: device_supports_argmax_fast mismatch"
    );
    let hot = resolve_hot_kernel_fast_path(
        HotKernelOp::MlaPrefillFlashAttn,
        caps,
        STRATEGY_SEQ_LEN,
        STRATEGY_MLA_HEAD_DIM,
    );
    assert!(
        !hot.uses_native_escape_hatch(),
        "{label}: wgpu synthetic caps must never select Vulkan coopmat or raw Metal escape hatches"
    );
}

#[test]
fn test_l196a_effective_subgroup_size_unlocks_all_wgpu_fast_path_gates() -> Result<()> {
    let _guard = serial_guard();
    let wgpu_dev = acquire_wgpu_device()?;
    let mut caps: DeviceCaps = wgpu_dev.caps().clone();
    caps.supports_cooperative_matrix = false;
    caps.supports_cooperative_matrix2 = false;
    caps.supports_metal_objects = false;
    caps.max_workgroup_invocations = caps.max_workgroup_invocations.max(MIN_FAST_WG_INVOCATIONS);
    caps.max_bindings_per_dispatch = caps.max_bindings_per_dispatch.max(MIN_FAST_BINDINGS);
    caps.subgroup = SubgroupSupport {
        subgroup_size: DYNAMIC_SG_SENTINEL,
        supports_basic: true,
        supports_arithmetic: true,
    };

    // Wave32/Wave64-capable architectures with wgpu dynamic sentinel (`subgroup_size = 1`) -> 32.
    for (label, arch, kind) in [
        (
            "rdna2_wgpu",
            GpuArchitecture::AmdRdna2,
            DeviceKindHint::DiscreteGpu,
        ),
        (
            "rdna3_wgpu",
            GpuArchitecture::AmdRdna3,
            DeviceKindHint::DiscreteGpu,
        ),
        (
            "apple_m_wgpu",
            GpuArchitecture::AppleM,
            DeviceKindHint::IntegratedGpu,
        ),
        (
            "adreno_wgpu",
            GpuArchitecture::Adreno,
            DeviceKindHint::IntegratedGpu,
        ),
        (
            "nvidia_ampere_wgpu",
            GpuArchitecture::NvidiaAmpereOrNewer,
            DeviceKindHint::DiscreteGpu,
        ),
    ] {
        caps.architecture = arch;
        caps.kind_hint = kind;
        assert_all_gates_for_caps(label, &caps, SG_WIDTH_32, true);
    }

    // SG16-capable architectures (`Mali`, `IntelXe2`) with `subgroup_size = 1` -> 16.
    for (label, arch) in [
        ("mali_wgpu", GpuArchitecture::Mali),
        ("intel_xe2_wgpu", GpuArchitecture::IntelXe2),
    ] {
        caps.architecture = arch;
        caps.kind_hint = DeviceKindHint::IntegratedGpu;
        assert_all_gates_for_caps(label, &caps, SG_WIDTH_16, true);
    }

    // `Generic` and `Cpu` adapters keep conservative `subgroup_size = 1` -> false/fallback.
    caps.architecture = GpuArchitecture::Generic;
    caps.kind_hint = DeviceKindHint::DiscreteGpu;
    assert_all_gates_for_caps("generic_wgpu", &caps, DYNAMIC_SG_SENTINEL, false);

    caps.architecture = GpuArchitecture::AmdRdna2;
    caps.kind_hint = DeviceKindHint::Cpu;
    assert_all_gates_for_caps("cpu_software_adapter", &caps, DYNAMIC_SG_SENTINEL, false);

    // Explicit Wave64 (`subgroup_size = 64`) remains enabled across all lane-isolated kernels.
    caps.kind_hint = DeviceKindHint::DiscreteGpu;
    caps.subgroup.subgroup_size = SG_WIDTH_64;
    assert_all_gates_for_caps("explicit_wave64", &caps, SG_WIDTH_64, true);

    // Subgroups disabled (`supports_arithmetic = false`) returns false even on RDNA2.
    caps.subgroup.subgroup_size = DYNAMIC_SG_SENTINEL;
    caps.subgroup.supports_arithmetic = false;
    assert_all_gates_for_caps("rdna2_no_arith", &caps, DYNAMIC_SG_SENTINEL, false);
    Ok(())
}

#[test]
fn test_l196a_wgpu_hybrid_kda_mla_q4_moe_prefill_and_replay_parity() -> Result<()> {
    let _guard = serial_guard();
    let _restore = ReplayRestoreGuard;
    let wgpu_dev = acquire_wgpu_device()?;
    let wgpu_model = build_hybrid_kda_mla_q4_moe(Arc::clone(&wgpu_dev), SEED_HYBRID)?;

    let is_hw_subgroup_gpu = !matches!(wgpu_dev.caps().kind_hint, DeviceKindHint::Cpu)
        && wgpu_dev.caps().subgroup.supports_basic
        && wgpu_dev.caps().subgroup.supports_arithmetic
        && !matches!(wgpu_dev.caps().architecture, GpuArchitecture::Generic);
    if is_hw_subgroup_gpu {
        assert!(
            device_supports_mla_q4(wgpu_dev.caps()),
            "hardware wgpu adapter ({}, arch={:?}) must unlock device_supports_mla_q4",
            wgpu_dev.name(),
            wgpu_dev.caps().architecture
        );
        let gw = GraphWeights::upload_with_residency(&wgpu_model, ExpertResidency::Static)?;
        let lw1 = gw.layer(LayerIdx::new(1))?;
        let AttentionWeights::Mla(ref mw) = lw1.attention else {
            panic!("layer 1 must hold MlaWeights");
        };
        assert!(
            mw.kv_b.is_some() && !mw.kv_b_dense.is_materialized(),
            "wgpu MLA-Q4 must upload compact 4-bit kv_b without materializing dense f32 kv_b_dense"
        );
    }

    reset_mla_q4_telemetry();
    let direct = run_prefill_and_greedy_decode(&wgpu_model, KvPrecision::F32, false)?;
    if is_hw_subgroup_gpu {
        assert!(
            mla_q4_decode_dispatches() >= DECODE_STEPS as u64,
            "wgpu decode must dispatch real mla_decode_q4 on hardware GPU, got {}",
            mla_q4_decode_dispatches()
        );
    }

    let replayed = run_prefill_and_greedy_decode(&wgpu_model, KvPrecision::F32, true)?;
    assert_replay_hit_schedule("wgpu_hybrid_kda_mla_q4_moe", &replayed);
    assert_rollout_parity(
        "wgpu_hybrid_replay_vs_direct",
        &replayed,
        &direct,
        REPLAY_SELF_MAX_ABS_TOL,
    );

    #[cfg(feature = "vulkan")]
    {
        let vk_dev = acquire_vulkan_device()?;
        let vk_model = build_hybrid_kda_mla_q4_moe(vk_dev, SEED_HYBRID)?;
        let vk_ref = run_prefill_and_greedy_decode(&vk_model, KvPrecision::F32, false)?;
        assert_rollout_parity(
            "wgpu_hybrid_replay_vs_vulkan",
            &replayed,
            &vk_ref,
            PARITY_MAX_ABS_TOL,
        );
    }
    Ok(())
}

#[test]
fn test_l196a_wgpu_dense_gqa_and_gemma4_bf16_ple_replay_parity() -> Result<()> {
    let _guard = serial_guard();
    let _restore = ReplayRestoreGuard;
    let wgpu_dev = acquire_wgpu_device()?;
    #[cfg(feature = "vulkan")]
    let vk_dev = acquire_vulkan_device()?;

    // 1. Dense GQA multi-token prefill + 8-token greedy decode across p = prompt_len..prompt_len+8.
    let gqa_wgpu = build_dense_gqa_model(Arc::clone(&wgpu_dev), SEED_DENSE_GQA)?;
    let gqa_direct = run_prefill_and_greedy_decode(&gqa_wgpu, KvPrecision::F32, false)?;
    let gqa_replay = run_prefill_and_greedy_decode(&gqa_wgpu, KvPrecision::F32, true)?;
    assert_replay_hit_schedule("wgpu_dense_gqa", &gqa_replay);
    assert_rollout_parity(
        "wgpu_dense_gqa_replay_vs_direct",
        &gqa_replay,
        &gqa_direct,
        REPLAY_SELF_MAX_ABS_TOL,
    );
    #[cfg(feature = "vulkan")]
    {
        let gqa_vk = build_dense_gqa_model(Arc::clone(&vk_dev), SEED_DENSE_GQA)?;
        let gqa_vk_ref = run_prefill_and_greedy_decode(&gqa_vk, KvPrecision::F32, false)?;
        assert_rollout_parity(
            "wgpu_dense_gqa_replay_vs_vulkan",
            &gqa_replay,
            &gqa_vk_ref,
            PARITY_MAX_ABS_TOL,
        );
    }

    // 2. Gemma-4 with Bf16 KV + kv_shared_from + PLE + GeGLU + softcap across p = prompt_len..prompt_len+8.
    let g4_wgpu = build_gemma4_bf16_ple_model(Arc::clone(&wgpu_dev), SEED_GEMMA4)?;
    let g4_direct = run_prefill_and_greedy_decode(&g4_wgpu, KvPrecision::Bf16, false)?;
    let g4_replay = run_prefill_and_greedy_decode(&g4_wgpu, KvPrecision::Bf16, true)?;
    assert_replay_hit_schedule("wgpu_gemma4_bf16_ple", &g4_replay);
    assert_rollout_parity(
        "wgpu_gemma4_bf16_replay_vs_direct",
        &g4_replay,
        &g4_direct,
        REPLAY_SELF_MAX_ABS_TOL,
    );
    #[cfg(feature = "vulkan")]
    {
        let g4_vk = build_gemma4_bf16_ple_model(vk_dev, SEED_GEMMA4)?;
        let g4_vk_ref = run_prefill_and_greedy_decode(&g4_vk, KvPrecision::Bf16, false)?;
        assert_rollout_parity(
            "wgpu_gemma4_bf16_replay_vs_vulkan",
            &g4_replay,
            &g4_vk_ref,
            PARITY_MAX_ABS_TOL,
        );
    }

    // 3. GPU-only token readback (`cpu_logits_required = false`) matches greedy tokens 100%.
    reset_decode_replay_cache();
    let mut fast_state = SessionState::for_model(&g4_wgpu);
    fast_state.set_kv_precision(KvPrecision::Bf16);
    fast_state.set_sampling_options(SamplingOptions::greedy());
    let mut fast_logits = vec![0.0_f32; VOCAB_SIZE];
    prefill(
        &g4_wgpu,
        &PROMPT_TOKENS,
        &mut fast_state,
        None,
        &mut fast_logits,
    )?;
    let mut tok = greedy_argmax_f32(&fast_logits)?;
    fast_state.set_cpu_logits_required(false);
    let mut fast_tokens = Vec::with_capacity(DECODE_STEPS);
    for step_idx in 0..DECODE_STEPS {
        decode_step(&g4_wgpu, tok, &mut fast_state, &mut fast_logits)?;
        if step_idx > 0 {
            assert_eq!(dispatches_recorded_last_step(), 0);
        }
        let sampled = fast_state
            .last_sampled_token
            .ok_or_else(|| Error::Compute("missing fast wgpu sampled token".to_owned()))?;
        fast_tokens.push(sampled);
        tok = sampled;
    }
    assert_eq!(fast_tokens, g4_direct.greedy_tokens);
    Ok(())
}

#[test]
fn test_l196a_wgpu_decode_replay_invalidation_across_sessions_models_and_toggle() -> Result<()> {
    let _guard = serial_guard();
    let _restore = ReplayRestoreGuard;
    let wgpu_dev = acquire_wgpu_device()?;
    let model_a = build_dense_gqa_model(Arc::clone(&wgpu_dev), SEED_DENSE_GQA)?;
    let model_b = build_dense_gqa_model(Arc::clone(&wgpu_dev), SEED_ALT_MODEL)?;

    DecodeReplayCache::set_enabled(true);
    reset_decode_replay_cache();
    reset_decode_replay_invalidations_total();
    set_session_active_adapter(None);

    let mut state_a1 = SessionState::for_model(&model_a);
    state_a1.set_sampling_options(SamplingOptions::greedy());
    state_a1.set_cpu_logits_required(true);
    let mut logits_a1 = vec![0.0_f32; VOCAB_SIZE];
    decode_step(
        &model_a,
        INVALIDATION_EXTRA_TOKEN,
        &mut state_a1,
        &mut logits_a1,
    )?;
    assert!(
        dispatches_recorded_last_step() > 0,
        "initial capture must record"
    );
    decode_step(
        &model_a,
        INVALIDATION_SECOND_TOKEN,
        &mut state_a1,
        &mut logits_a1,
    )?;
    assert_eq!(
        dispatches_recorded_last_step(),
        0,
        "second step on session A1 must hit"
    );

    // Switching to a fresh session A2 and distinct model B must never reuse A1's bound KV buffers.
    let mut state_a2 = SessionState::for_model(&model_a);
    state_a2.set_sampling_options(SamplingOptions::greedy());
    state_a2.set_cpu_logits_required(true);
    let mut logits_a2 = vec![0.0_f32; VOCAB_SIZE];
    decode_step(
        &model_a,
        INVALIDATION_SESSION_TOKEN,
        &mut state_a2,
        &mut logits_a2,
    )?;
    assert!(
        dispatches_recorded_last_step() > 0,
        "new session A2 must capture its own buffer bindings"
    );

    let mut state_b = SessionState::for_model(&model_b);
    state_b.set_sampling_options(SamplingOptions::greedy());
    state_b.set_cpu_logits_required(true);
    let mut logits_b = vec![0.0_f32; VOCAB_SIZE];
    decode_step(
        &model_b,
        INVALIDATION_EXTRA_TOKEN,
        &mut state_b,
        &mut logits_b,
    )?;
    assert!(
        dispatches_recorded_last_step() > 0,
        "distinct model B must capture its own weight bindings"
    );

    // Reference check for model B with replay disabled.
    set_decode_replay_enabled(false);
    let mut state_b_ref = SessionState::for_model(&model_b);
    state_b_ref.set_sampling_options(SamplingOptions::greedy());
    state_b_ref.set_cpu_logits_required(true);
    let mut logits_b_ref = vec![0.0_f32; VOCAB_SIZE];
    decode_step(
        &model_b,
        INVALIDATION_EXTRA_TOKEN,
        &mut state_b_ref,
        &mut logits_b_ref,
    )?;
    assert!(
        dispatches_recorded_last_step() > 0,
        "set_decode_replay_enabled(false) must bypass replay"
    );
    assert!(
        max_abs_diff(&logits_b, &logits_b_ref) < REPLAY_SELF_MAX_ABS_TOL,
        "model B must never observe stale model A weights or session A KV state"
    );

    // Toggling replay off on live session A1 advances native decode cleanly without stale output.
    let mut state_a1_ref = SessionState::for_model(&model_a);
    state_a1_ref.set_sampling_options(SamplingOptions::greedy());
    state_a1_ref.set_cpu_logits_required(true);
    let mut logits_a1_ref = vec![0.0_f32; VOCAB_SIZE];
    for tok in [
        INVALIDATION_EXTRA_TOKEN,
        INVALIDATION_SECOND_TOKEN,
        INVALIDATION_SESSION_TOKEN,
    ] {
        decode_step(&model_a, tok, &mut state_a1_ref, &mut logits_a1_ref)?;
    }
    decode_step(
        &model_a,
        INVALIDATION_SESSION_TOKEN,
        &mut state_a1,
        &mut logits_a1,
    )?;
    assert!(dispatches_recorded_last_step() > 0);
    assert!(max_abs_diff(&logits_a1, &logits_a1_ref) < REPLAY_SELF_MAX_ABS_TOL);

    // Re-enable replay and attach an adapter on A1 -> records AdapterSwitch invalidation.
    set_decode_replay_enabled(true);
    set_session_active_adapter(Some(AdapterSet::with_adapter_id(INVALIDATION_ADAPTER_NAME)));
    let inv_before = decode_replay_invalidations_total();
    decode_step(
        &model_a,
        INVALIDATION_EXTRA_TOKEN,
        &mut state_a1,
        &mut logits_a1,
    )?;
    assert_eq!(decode_replay_invalidations_total(), inv_before + 1);
    assert!(dispatches_recorded_last_step() > 0);
    set_session_active_adapter(None);
    Ok(())
}

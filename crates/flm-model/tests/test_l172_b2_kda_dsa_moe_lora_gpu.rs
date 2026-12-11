// verification-level: V5
//! GPU parity, $O(1)$ copy-count, and `LoRA` verification tests for `L172.B.2`:
//! 1. Pure-GPU [`KdaAttention::forward_batch_gpu`] multi-token prefill + state parity vs CPU
//!    (`0` host `qmm` projection fallback on Vulkan and cached GPU weights across calls).
//! 2. Persistent contiguous `[capacity, index_head_dim]` GPU `DSA` Lightning Indexer key cache on
//!    [`MlaKvCache`] with $O(1)$ (`<= 1`) key buffer copy per decode step (`pos = 1` == `pos = 16`)
//!    and seamless prefill -> GPU decode parity vs CPU.
//! 3. Active `LoRA` adapter recording in `GraphRecorder::record_moe` (`shared_gate_lora`,
//!    `shared_up_lora`, `shared_down_lora`, `router_gate_lora`, and per-expert `PagedExpertLoraBank`)
//!    matching CPU `MoeBlock::forward` within `TOL_QMV_CPU_GPU_F32` (`8e-3`) and diverging cleanly vs zero `LoRA`.
#![cfg(test)]

use std::sync::Arc;

use fast_rands::RomuDuoJrRand;
use flm_common::{AttentionKind, CfgIdx, LayerIdx, LayerPlan, MlpKind};
use flm_model::{
    ModelConfig,
    constants::{
        KDA_CONV_KERNEL_SIZE, KDA_HEAD_DIM, KDA_PROJ_DIM, NIBBLES_PER_U32, NUM_ATTENTION_HEADS,
        QUANT_GROUP_SIZE,
    },
    model::{
        AttentionModule, DecoderLayer, ForwardParams, LayerState, MlpModule, Model,
        graph_weights::{ExpertResidency, GraphWeights},
    },
    modules::{
        dense_mlp::DenseMlp,
        kda::{KdaAttention, KdaConvState, KdaCpuWeights, KdaProjections, KdaRecurrentState},
        linear::QuantLinear,
        lora::{LoraDelta, PagedExpertLoraBank},
        mla::{
            DsaLightningIndexer, DsaSpec, MlaAttention, MlaProjections,
            record::{dsa_indexer_key_copy_count, reset_dsa_indexer_key_copy_count},
        },
        moe::{ExpertBundle, MoeBlock},
        norm::RmsNorm,
    },
};
use flm_ops::{CpuDevice, registry::KernelRegistry};
use flm_testkit::{
    gpu,
    rng::{bf16_exact_signed, next_u32},
};
use gpu_compute::{CommandStream, ComputeDevice, DeviceAlloc, vulkan::Context};

const COMPACT_HIDDEN: usize = 256;
const COMPACT_VOCAB: usize = 256;
const COMPACT_VOCAB_U32: u32 = 256;
const COMPACT_DENSE_INTER: usize = 128;
const COMPACT_MOE_INTER: usize = 128;
const COMPACT_SHARED_INTER: usize = 128;
const COMPACT_NUM_EXPERTS: usize = 16;
const COMPACT_LORA_RANK: usize = 8;
const COMPACT_LORA_SCALE: f32 = 2.0;
const TEST_MAX_SEQ_LEN: usize = 64;
const TEST_ARENA_WORDS: usize = 512 * 1024;

const KDA_PREFILL_TOKENS_WY: usize = 20;
const KDA_PREFILL_TOKENS_LORA: usize = 9;
const QWEN_NUM_HEADS: usize = 8;
const QWEN_HEAD_DIM: usize = 64;
const QWEN_PROJ_DIM: usize = QWEN_NUM_HEADS * QWEN_HEAD_DIM;

const MLA_TEST_HEADS: usize = 4;
const MLA_Q_LORA_RANK: usize = 64;
const MLA_KV_LORA_RANK: usize = 64;
const MLA_QK_NOPE_DIM: usize = 64;
const MLA_QK_ROPE_DIM: usize = 64;
const MLA_QK_HEAD_DIM: usize = MLA_QK_NOPE_DIM + MLA_QK_ROPE_DIM;
const MLA_V_HEAD_DIM: usize = 64;
const MLA_ROPE_THETA: f64 = 10_000.0;
const DSA_TEST_HEADS: u32 = 4;
const DSA_TEST_HEAD_DIM: u32 = 64;
const DSA_TEST_TOPK: u32 = 4;
const DSA_TOTAL_STEPS: usize = 17;
const DSA_TOTAL_STEPS_U32: u32 = 17;
const DSA_PREFILL_SPLIT: usize = 12;
const TOKEN_STRIDE: u32 = 11;
const TOKEN_OFFSET: u32 = 5;

const RMS_NORM_EPS: f32 = 1.0e-6;
const AMP_EMBED: f32 = 1.0 / 16.0;
const AMP_PROJ: f32 = 1.0 / 512.0;
const AMP_HEAD: f32 = 1.0 / 64.0;
const AMP_LORA: f32 = 0.25;
/// CPU `BlockQ8_1` integer `qmm` vs GPU `f32` QMV/GEMM parity tolerance (`TOL_QMV_CPU_GPU_F32`, `docs/design/conformance_and_benchmarks.md` §9.3).
const PARITY_MAX_ABS_TOL: f32 = 8.0e-3;
const MIN_LORA_DIFF: f32 = 1.0e-2;
const ROUTER_GATE_SCALE: f32 = 4.0;

const TARGET_KDA_Q: &str = "model.layers.0.attention.q_proj";
const TARGET_KDA_K: &str = "model.layers.0.attention.k_proj";
const TARGET_KDA_V: &str = "model.layers.0.attention.v_proj";
const TARGET_KDA_F: &str = "model.layers.0.attention.f_proj";
const TARGET_KDA_B: &str = "model.layers.0.attention.b_proj";
const TARGET_KDA_G: &str = "model.layers.0.attention.g_proj";
const TARGET_KDA_O: &str = "model.layers.0.attention.o_proj";
const TARGET_SHARED_GATE: &str = "model.layers.0.mlp.shared_experts.gate_proj";
const TARGET_SHARED_UP: &str = "model.layers.0.mlp.shared_experts.up_proj";
const TARGET_SHARED_DOWN: &str = "model.layers.0.mlp.shared_experts.down_proj";
const TARGET_ROUTER_GATE: &str = "model.layers.0.mlp.gate.weight";

const COMPACT_CONFIG_JSON: &str = r#"{
  "architectures": ["BailingMoeForCausalLM"],
  "model_type": "bailing_moe",
  "eos_token_id": 2,
  "hidden_act": "silu",
  "hidden_size": 256,
  "intermediate_size": 128,
  "moe_intermediate_size": 128,
  "moe_shared_expert_intermediate_size": 128,
  "num_hidden_layers": 1,
  "num_attention_heads": 4,
  "num_key_value_heads": 4,
  "head_dim": 64,
  "vocab_size": 256,
  "max_position_embeddings": 128,
  "num_experts": 16,
  "num_experts_per_tok": 8,
  "n_group": 8,
  "topk_group": 4,
  "topk_method": "noaux_tc",
  "score_function": "sigmoid",
  "routed_scaling_factor": 2.5,
  "first_k_dense_replace": 0,
  "layer_group_size": 1,
  "q_lora_rank": 64,
  "kv_lora_rank": 64,
  "qk_head_dim": 128,
  "qk_nope_head_dim": 64,
  "qk_rope_head_dim": 64,
  "rotary_dim": 64,
  "v_head_dim": 64,
  "rms_norm_eps": 1e-6,
  "rope_theta": 10000.0
}"#;

#[derive(Clone, Copy)]
struct MoeLoraMask {
    shared: bool,
    router: bool,
    expert: bool,
}

fn compute_err(err: impl std::fmt::Display) -> flm_common::Error {
    flm_common::Error::Compute(err.to_string())
}

fn with_telemetry_lock<R>(f: impl FnOnce() -> R) -> R {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let guard = match LOCK.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    let out = f();
    drop(guard);
    out
}

type VulkanSetup = (Arc<dyn ComputeDevice>, Arc<KernelRegistry>);

fn setup_vulkan() -> flm_common::Result<Option<VulkanSetup>> {
    static SHARED_VULKAN: std::sync::OnceLock<Result<Option<VulkanSetup>, String>> =
        std::sync::OnceLock::new();

    let cached = SHARED_VULKAN.get_or_init(|| {
        let ctx = match Context::new() {
            Ok(c) => Arc::new(c),
            Err(err) => {
                assert!(
                    !gpu::require_gpu_env(),
                    "Vulkan context creation failed while {} is set: {err}",
                    gpu::ENV_REQUIRE_GPU
                );
                gpu::warn_no_gpu();
                return Ok(None);
            }
        };
        let device: Arc<dyn ComputeDevice> = ctx;
        let registry = KernelRegistry::new(Arc::clone(&device)).map_err(|e| e.to_string())?;
        Ok(Some((device, Arc::new(registry))))
    });
    match cached {
        Ok(Some((dev, reg))) => Ok(Some((Arc::clone(dev), Arc::clone(reg)))),
        Ok(None) => Ok(None),
        Err(msg) => Err(flm_common::Error::Compute(msg.clone())),
    }
}

fn seeded_quant(in_features: usize, out_features: usize, seed: u64, amp: f32) -> QuantLinear {
    let mut rng = RomuDuoJrRand::with_seed(seed);
    let words = out_features.saturating_mul(in_features.div_euclid(NIBBLES_PER_U32));
    let groups = out_features.saturating_mul(in_features.div_euclid(QUANT_GROUP_SIZE));
    let mut w_q = Vec::with_capacity(words);
    for _ in 0..words {
        w_q.push(next_u32(&mut rng));
    }
    let mut scales = Vec::with_capacity(groups);
    let mut biases = Vec::with_capacity(groups);
    for _ in 0..groups {
        scales.push(half::bf16::from_f32(bf16_exact_signed(&mut rng, amp)));
        biases.push(half::bf16::from_f32(bf16_exact_signed(&mut rng, amp)));
    }
    QuantLinear::new(
        in_features,
        out_features,
        QUANT_GROUP_SIZE,
        w_q,
        scales,
        biases,
    )
}

fn seeded_f32_vec(len: usize, seed: u64, amp: f32) -> Vec<f32> {
    let mut rng = RomuDuoJrRand::with_seed(seed);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        out.push(bf16_exact_signed(&mut rng, amp));
    }
    out
}

fn seeded_lora(
    target: &str,
    in_features: usize,
    out_features: usize,
    rank: usize,
    seed: u64,
) -> flm_common::Result<LoraDelta> {
    let a = seeded_f32_vec(rank.saturating_mul(in_features), seed, AMP_LORA);
    let b = seeded_f32_vec(
        out_features.saturating_mul(rank),
        seed.wrapping_add(1),
        AMP_LORA,
    );
    LoraDelta::new_with_scale(target, in_features, out_features, COMPACT_LORA_SCALE, a, b)
}

fn max_abs_diff(lhs: &[f32], rhs: &[f32]) -> f32 {
    lhs.iter()
        .zip(rhs.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

fn build_compact_model(
    ctx: &Arc<dyn ComputeDevice>,
    attention: AttentionModule,
    mlp: MlpModule,
) -> flm_common::Result<Model> {
    let attn_kind = match attention {
        AttentionModule::Gqa(_) => AttentionKind::Gqa,
        AttentionModule::Mla(_) => AttentionKind::Mla,
        AttentionModule::Kda(_) => AttentionKind::Kda,
        AttentionModule::Mamba2(_) => AttentionKind::Mamba2,
        AttentionModule::Rwkv7(_) => AttentionKind::Rwkv7,
    };
    let mlp_kind = match mlp {
        MlpModule::Dense(_) => MlpKind::Dense,
        MlpModule::Moe(_) => MlpKind::Moe,
    };
    let plan = LayerPlan {
        layer_idx: LayerIdx::new(0),
        attention: attn_kind,
        attn_cfg: CfgIdx::new(0),
        mlp: mlp_kind,
        mlp_cfg: CfgIdx::new(0),
    };
    let layer = DecoderLayer {
        layer_idx: LayerIdx::new(0),
        plan,
        input_layernorm: RmsNorm::new(
            COMPACT_HIDDEN,
            RMS_NORM_EPS,
            seeded_f32_vec(COMPACT_HIDDEN, 0x7001, 0.5),
        ),
        post_self_attn_layernorm: None,
        attention,
        post_attention_layernorm: RmsNorm::new(
            COMPACT_HIDDEN,
            RMS_NORM_EPS,
            seeded_f32_vec(COMPACT_HIDDEN, 0x7002, 0.5),
        ),
        post_feedforward_layernorm: None,
        mlp,
        prerouter: None,
    };
    let mut cfg = ModelConfig::from_json_str(COMPACT_CONFIG_JSON)?;
    cfg.num_hidden_layers = 1;
    cfg.vocab_size = COMPACT_VOCAB;
    Ok(Model::new(
        Arc::clone(ctx),
        cfg,
        vec![plan],
        seeded_quant(COMPACT_HIDDEN, COMPACT_VOCAB, 0x7101, AMP_EMBED),
        vec![layer],
        RmsNorm::new(
            COMPACT_HIDDEN,
            RMS_NORM_EPS,
            seeded_f32_vec(COMPACT_HIDDEN, 0x7003, 0.5),
        ),
        seeded_quant(COMPACT_HIDDEN, COMPACT_VOCAB, 0x7102, AMP_HEAD),
    ))
}

fn build_kda_fixture(
    hidden: usize,
    num_heads: usize,
    head_dim: usize,
    is_qwen: bool,
    with_lora: bool,
) -> flm_common::Result<KdaAttention> {
    let proj_dim = num_heads.saturating_mul(head_dim);
    let mut kda = KdaAttention::new(
        KdaProjections {
            q_proj: seeded_quant(hidden, proj_dim, 0x1001, AMP_PROJ),
            k_proj: seeded_quant(hidden, proj_dim, 0x1002, AMP_PROJ),
            v_proj: seeded_quant(hidden, proj_dim, 0x1003, AMP_PROJ),
            f_proj: seeded_quant(hidden, proj_dim, 0x1004, AMP_PROJ),
            b_proj: seeded_quant(hidden, num_heads, 0x1005, AMP_PROJ),
            g_proj: seeded_quant(hidden, proj_dim, 0x1006, AMP_PROJ),
            o_proj: seeded_quant(proj_dim, hidden, 0x1007, AMP_PROJ),
        },
        KdaCpuWeights {
            q_conv_weight: seeded_f32_vec(proj_dim * KDA_CONV_KERNEL_SIZE, 0x1101, 0.2),
            k_conv_weight: seeded_f32_vec(proj_dim * KDA_CONV_KERNEL_SIZE, 0x1102, 0.2),
            v_conv_weight: seeded_f32_vec(proj_dim * KDA_CONV_KERNEL_SIZE, 0x1103, 0.2),
            a_log: seeded_f32_vec(num_heads, 0x1104, 0.25),
            dt_bias: seeded_f32_vec(proj_dim, 0x1105, 0.15),
            o_norm: RmsNorm::new(
                head_dim,
                RMS_NORM_EPS,
                seeded_f32_vec(head_dim, 0x1106, 0.8),
            ),
        },
    );
    kda.is_qwen = is_qwen;
    if with_lora {
        kda.q_lora = Some(seeded_lora(
            TARGET_KDA_Q,
            hidden,
            proj_dim,
            COMPACT_LORA_RANK,
            0x1201,
        )?);
        kda.k_lora = Some(seeded_lora(
            TARGET_KDA_K,
            hidden,
            proj_dim,
            COMPACT_LORA_RANK,
            0x1203,
        )?);
        kda.v_lora = Some(seeded_lora(
            TARGET_KDA_V,
            hidden,
            proj_dim,
            COMPACT_LORA_RANK,
            0x1205,
        )?);
        kda.f_lora = Some(seeded_lora(
            TARGET_KDA_F,
            hidden,
            proj_dim,
            COMPACT_LORA_RANK,
            0x1207,
        )?);
        kda.b_lora = Some(seeded_lora(
            TARGET_KDA_B,
            hidden,
            num_heads,
            COMPACT_LORA_RANK,
            0x1209,
        )?);
        kda.g_lora = Some(seeded_lora(
            TARGET_KDA_G,
            hidden,
            proj_dim,
            COMPACT_LORA_RANK,
            0x120B,
        )?);
        kda.o_lora = Some(seeded_lora(
            TARGET_KDA_O,
            proj_dim,
            hidden,
            COMPACT_LORA_RANK,
            0x120D,
        )?);
    }
    Ok(kda)
}

fn assert_kda_prefill_parity(
    device_output: &[f32],
    host_output: &[f32],
    dev_convs: (&KdaConvState, &KdaConvState, &KdaConvState),
    host_convs: (&KdaConvState, &KdaConvState, &KdaConvState),
    dev_recurrent: &KdaRecurrentState,
    host_recurrent: &KdaRecurrentState,
) {
    let out_diff = max_abs_diff(device_output, host_output);
    assert!(
        out_diff < PARITY_MAX_ABS_TOL,
        "KDA prefill output max_abs_diff {out_diff} >= {PARITY_MAX_ABS_TOL}"
    );
    for (label, dev_buf, host_buf) in [
        ("conv_q", &dev_convs.0.buffer, &host_convs.0.buffer),
        ("conv_k", &dev_convs.1.buffer, &host_convs.1.buffer),
        ("conv_v", &dev_convs.2.buffer, &host_convs.2.buffer),
    ] {
        let diff = max_abs_diff(dev_buf, host_buf);
        assert!(
            diff < PARITY_MAX_ABS_TOL,
            "KDA {label} state max_abs_diff {diff} >= {PARITY_MAX_ABS_TOL}"
        );
    }
    let ssm_diff = max_abs_diff(&dev_recurrent.state, &host_recurrent.state);
    assert!(
        ssm_diff < PARITY_MAX_ABS_TOL,
        "KDA recurrent ssm state max_abs_diff {ssm_diff} >= {PARITY_MAX_ABS_TOL}"
    );
    assert!(
        dev_convs.0.device_buffer().is_some() && dev_recurrent.device_state().is_some(),
        "forward_batch_gpu must populate device-resident conv and ssm buffers"
    );
}

#[test]
fn test_kda_forward_batch_gpu_pure_vulkan_parity_and_weight_cache() -> flm_common::Result<()> {
    with_telemetry_lock(run_kda_forward_batch_gpu_pure_vulkan_parity_and_weight_cache)
}

fn run_kda_forward_batch_gpu_pure_vulkan_parity_and_weight_cache() -> flm_common::Result<()> {
    let Some((_ctx, registry)) = setup_vulkan()? else {
        return Ok(());
    };
    let kda = build_kda_fixture(
        COMPACT_HIDDEN,
        NUM_ATTENTION_HEADS,
        KDA_HEAD_DIM,
        false,
        false,
    )?;
    let x_batch = seeded_f32_vec(KDA_PREFILL_TOKENS_WY * COMPACT_HIDDEN, 0x2001, 0.5);

    let mut host_query_conv = KdaConvState::with_dim(KDA_PROJ_DIM);
    let mut host_key_conv = KdaConvState::with_dim(KDA_PROJ_DIM);
    let mut host_value_conv = KdaConvState::with_dim(KDA_PROJ_DIM);
    host_query_conv.buffer = seeded_f32_vec(host_query_conv.buffer.len(), 0x2011, 0.1);
    host_key_conv.buffer = seeded_f32_vec(host_key_conv.buffer.len(), 0x2012, 0.1);
    host_value_conv.buffer = seeded_f32_vec(host_value_conv.buffer.len(), 0x2013, 0.1);
    let mut host_recurrent = KdaRecurrentState::with_dim(NUM_ATTENTION_HEADS, KDA_HEAD_DIM);
    host_recurrent.state = seeded_f32_vec(host_recurrent.state.len(), 0x2014, 0.05);

    let mut dev_query_conv = host_query_conv.clone();
    let mut dev_key_conv = host_key_conv.clone();
    let mut dev_value_conv = host_value_conv.clone();
    let mut dev_recurrent = host_recurrent.clone();

    let mut host_output = vec![0.0_f32; KDA_PREFILL_TOKENS_WY * COMPACT_HIDDEN];
    let host_qmm_start = flm_quant::matmul::qmm_invocations();
    kda.forward_batch(
        &x_batch,
        KDA_PREFILL_TOKENS_WY,
        (
            &mut host_query_conv,
            &mut host_key_conv,
            &mut host_value_conv,
        ),
        &mut host_recurrent,
        &mut host_output,
    );
    let host_qmm_delta = flm_quant::matmul::qmm_invocations().saturating_sub(host_qmm_start);
    assert!(
        host_qmm_delta > 0,
        "CPU forward_batch baseline must record host qmm invocations"
    );

    let mut device_output = vec![0.0_f32; KDA_PREFILL_TOKENS_WY * COMPACT_HIDDEN];
    let dev_qmm_start = flm_quant::matmul::qmm_invocations();
    let initial_upload_start = flm_ops::registry::gpu_weight_upload_bytes();
    kda.forward_batch_gpu(
        &registry,
        &x_batch,
        KDA_PREFILL_TOKENS_WY,
        (&mut dev_query_conv, &mut dev_key_conv, &mut dev_value_conv),
        &mut dev_recurrent,
        &mut device_output,
    )?;
    let dev_qmm_delta = flm_quant::matmul::qmm_invocations().saturating_sub(dev_qmm_start);
    let initial_upload_bytes =
        flm_ops::registry::gpu_weight_upload_bytes().saturating_sub(initial_upload_start);
    assert_eq!(
        dev_qmm_delta, 0,
        "Vulkan KdaAttention::forward_batch_gpu must execute 0 host CPU qmm projections"
    );
    assert!(
        initial_upload_bytes > 0,
        "First KdaAttention::forward_batch_gpu call must upload projection weights to GPU"
    );

    assert_kda_prefill_parity(
        &device_output,
        &host_output,
        (&dev_query_conv, &dev_key_conv, &dev_value_conv),
        (&host_query_conv, &host_key_conv, &host_value_conv),
        &dev_recurrent,
        &host_recurrent,
    );

    let repeat_upload_start = flm_ops::registry::gpu_weight_upload_bytes();
    let mut cached_device_output = vec![0.0_f32; KDA_PREFILL_TOKENS_WY * COMPACT_HIDDEN];
    kda.forward_batch_gpu(
        &registry,
        &x_batch,
        KDA_PREFILL_TOKENS_WY,
        (&mut dev_query_conv, &mut dev_key_conv, &mut dev_value_conv),
        &mut dev_recurrent,
        &mut cached_device_output,
    )?;
    let repeat_upload_bytes =
        flm_ops::registry::gpu_weight_upload_bytes().saturating_sub(repeat_upload_start);
    assert_eq!(
        repeat_upload_bytes, 0,
        "Second KdaAttention::forward_batch_gpu call on same device must reuse cached GPU weights"
    );
    Ok(())
}

#[test]
fn test_kda_forward_batch_gpu_qwen_mode_and_active_lora_parity() -> flm_common::Result<()> {
    with_telemetry_lock(run_kda_forward_batch_gpu_qwen_mode_and_active_lora_parity)
}

fn run_kda_forward_batch_gpu_qwen_mode_and_active_lora_parity() -> flm_common::Result<()> {
    let Some((_ctx, registry)) = setup_vulkan()? else {
        return Ok(());
    };
    let baseline_kda =
        build_kda_fixture(COMPACT_HIDDEN, QWEN_NUM_HEADS, QWEN_HEAD_DIM, true, false)?;
    let adapted_kda = build_kda_fixture(COMPACT_HIDDEN, QWEN_NUM_HEADS, QWEN_HEAD_DIM, true, true)?;
    let x_batch = seeded_f32_vec(KDA_PREFILL_TOKENS_LORA * COMPACT_HIDDEN, 0x2501, 0.6);

    let mut baseline_output = vec![0.0_f32; KDA_PREFILL_TOKENS_LORA * COMPACT_HIDDEN];
    baseline_kda.forward_batch_gpu(
        &registry,
        &x_batch,
        KDA_PREFILL_TOKENS_LORA,
        (
            &mut KdaConvState::with_dim(QWEN_PROJ_DIM),
            &mut KdaConvState::with_dim(QWEN_PROJ_DIM),
            &mut KdaConvState::with_dim(QWEN_PROJ_DIM),
        ),
        &mut KdaRecurrentState::with_dim(QWEN_NUM_HEADS, QWEN_HEAD_DIM),
        &mut baseline_output,
    )?;

    let mut host_query_conv = KdaConvState::with_dim(QWEN_PROJ_DIM);
    let mut host_key_conv = KdaConvState::with_dim(QWEN_PROJ_DIM);
    let mut host_value_conv = KdaConvState::with_dim(QWEN_PROJ_DIM);
    let mut host_recurrent = KdaRecurrentState::with_dim(QWEN_NUM_HEADS, QWEN_HEAD_DIM);
    let mut host_output = vec![0.0_f32; KDA_PREFILL_TOKENS_LORA * COMPACT_HIDDEN];
    adapted_kda.forward_batch(
        &x_batch,
        KDA_PREFILL_TOKENS_LORA,
        (
            &mut host_query_conv,
            &mut host_key_conv,
            &mut host_value_conv,
        ),
        &mut host_recurrent,
        &mut host_output,
    );

    let mut dev_query_conv = KdaConvState::with_dim(QWEN_PROJ_DIM);
    let mut dev_key_conv = KdaConvState::with_dim(QWEN_PROJ_DIM);
    let mut dev_value_conv = KdaConvState::with_dim(QWEN_PROJ_DIM);
    let mut dev_recurrent = KdaRecurrentState::with_dim(QWEN_NUM_HEADS, QWEN_HEAD_DIM);
    let mut device_output = vec![0.0_f32; KDA_PREFILL_TOKENS_LORA * COMPACT_HIDDEN];
    let qmm_before = flm_quant::matmul::qmm_invocations();
    adapted_kda.forward_batch_gpu(
        &registry,
        &x_batch,
        KDA_PREFILL_TOKENS_LORA,
        (&mut dev_query_conv, &mut dev_key_conv, &mut dev_value_conv),
        &mut dev_recurrent,
        &mut device_output,
    )?;
    assert_eq!(
        flm_quant::matmul::qmm_invocations().saturating_sub(qmm_before),
        0,
        "Vulkan KDA LoRA batched prefill must execute 0 host qmm calls"
    );
    assert!(
        max_abs_diff(&device_output, &baseline_output) > MIN_LORA_DIFF,
        "Active KDA LoRA must diverge cleanly from zero-LoRA baseline"
    );
    let out_diff = max_abs_diff(&device_output, &host_output);
    assert!(
        out_diff < PARITY_MAX_ABS_TOL,
        "Qwen KDA LoRA GPU output max_abs_diff {out_diff} >= {PARITY_MAX_ABS_TOL}"
    );
    let ssm_diff = max_abs_diff(&dev_recurrent.state, &host_recurrent.state);
    assert!(
        ssm_diff < PARITY_MAX_ABS_TOL,
        "Qwen KDA LoRA GPU ssm max_abs_diff {ssm_diff} >= {PARITY_MAX_ABS_TOL}"
    );
    Ok(())
}

fn build_dsa_mla_module() -> flm_common::Result<MlaAttention> {
    let spec = DsaSpec {
        index_n_heads: DSA_TEST_HEADS,
        index_head_dim: DSA_TEST_HEAD_DIM,
        index_topk: DSA_TEST_TOPK,
    };
    let q_idx_dim = spec.query_total_dim();
    let indexer = DsaLightningIndexer::new(
        spec,
        seeded_quant(MLA_Q_LORA_RANK, q_idx_dim, 0x3101, 0.08),
        seeded_quant(COMPACT_HIDDEN, spec.key_dim(), 0x3102, 0.08),
        RmsNorm::new(
            spec.key_dim(),
            RMS_NORM_EPS,
            seeded_f32_vec(spec.key_dim(), 0x3103, 0.7),
        ),
        seeded_quant(COMPACT_HIDDEN, DSA_TEST_HEADS as usize, 0x3104, 0.12),
        MLA_ROPE_THETA,
    );
    let q_out = MLA_TEST_HEADS * MLA_QK_HEAD_DIM;
    let kv_compressed_dim = MLA_KV_LORA_RANK + MLA_QK_ROPE_DIM;
    let kv_expanded_dim = MLA_TEST_HEADS * (MLA_QK_NOPE_DIM + MLA_V_HEAD_DIM);
    let v_total = MLA_TEST_HEADS * MLA_V_HEAD_DIM;
    let mut mla = MlaAttention::new(
        MlaProjections {
            q_a_proj: seeded_quant(COMPACT_HIDDEN, MLA_Q_LORA_RANK, 0x3001, AMP_PROJ),
            q_a_layernorm: RmsNorm::new(
                MLA_Q_LORA_RANK,
                RMS_NORM_EPS,
                seeded_f32_vec(MLA_Q_LORA_RANK, 0x3002, 0.6),
            ),
            q_b_proj: seeded_quant(MLA_Q_LORA_RANK, q_out, 0x3003, AMP_PROJ),
            kv_a_proj_with_mqa: seeded_quant(COMPACT_HIDDEN, kv_compressed_dim, 0x3004, AMP_PROJ),
            kv_a_layernorm: RmsNorm::new(
                MLA_KV_LORA_RANK,
                RMS_NORM_EPS,
                seeded_f32_vec(MLA_KV_LORA_RANK, 0x3005, 0.6),
            ),
            kv_b_proj: seeded_quant(MLA_KV_LORA_RANK, kv_expanded_dim, 0x3006, AMP_PROJ),
            g_proj: None,
            dense: seeded_quant(v_total, COMPACT_HIDDEN, 0x3007, AMP_PROJ),
        },
        MLA_ROPE_THETA,
    )?;
    mla.dsa_indexer = Some(indexer);
    Ok(mla)
}

fn zero_compact_dense() -> DenseMlp {
    DenseMlp::new(
        QuantLinear::zeros(COMPACT_HIDDEN, COMPACT_DENSE_INTER),
        QuantLinear::zeros(COMPACT_HIDDEN, COMPACT_DENSE_INTER),
        QuantLinear::zeros(COMPACT_DENSE_INTER, COMPACT_HIDDEN),
    )
}

fn run_single_gpu_decode_step(
    ctx: &Arc<dyn ComputeDevice>,
    registry: &KernelRegistry,
    model: &Model,
    weights: &GraphWeights,
    device_state: &mut flm_model::ModelState,
    token_id: u32,
) -> flm_common::Result<(Vec<f32>, u64)> {
    let mut embedded = vec![0.0_f32; COMPACT_HIDDEN];
    model
        .word_embeddings
        .dequant_row(token_id as usize, &mut embedded);
    let h_buf = ctx.storage_from(&embedded).map_err(compute_err)?;
    let arena = ctx.storage::<u32>(TEST_ARENA_WORDS).map_err(compute_err)?;
    let out_logits_buf = ctx.storage::<f32>(COMPACT_VOCAB).map_err(compute_err)?;
    let counter_buf = ctx.storage_from(&[0_u32]).map_err(compute_err)?;

    reset_dsa_indexer_key_copy_count();
    {
        let params = ForwardParams {
            region_pool: None,
            kernels: registry,
            weights,
            state: device_state,
            h_buf: &h_buf,
            arena: &arena,
            out_logits: &out_logits_buf,
            hidden_clip: model.hidden_clip,
            clip_counter_buf: Some(&counter_buf),
            out_token_id: None,
            slot_pool: None,
            profiler: None,
            taps: None,
        };
        let mut cmd = CommandStream::recording(Arc::clone(ctx)).map_err(compute_err)?;
        model.record_forward(&mut cmd, &params)?;
        cmd.submit_and_wait().map_err(compute_err)?;
    }
    let copies = dsa_indexer_key_copy_count();
    for layer in &mut device_state.layers {
        if let LayerState::Mla(cache) = layer {
            cache.advance();
        }
    }
    let logits = out_logits_buf.read().map_err(compute_err)?;
    Ok((logits, copies))
}

#[test]
fn test_mla_dsa_indexer_o1_decode_copy_and_prefill_to_decode_parity() -> flm_common::Result<()> {
    with_telemetry_lock(run_mla_dsa_indexer_o1_decode_copy_and_prefill_to_decode_parity)
}

fn run_mla_dsa_indexer_o1_decode_copy_and_prefill_to_decode_parity() -> flm_common::Result<()> {
    let Some((ctx, registry)) = setup_vulkan()? else {
        return Ok(());
    };
    let mla = build_dsa_mla_module()?;
    let model = build_compact_model(
        &ctx,
        AttentionModule::Mla(mla),
        MlpModule::Dense(Box::new(zero_compact_dense())),
    )?;
    let weights = GraphWeights::upload(&model)?;

    let tokens: Vec<u32> = (0..DSA_TOTAL_STEPS_U32)
        .map(|idx| (idx * TOKEN_STRIDE + TOKEN_OFFSET) % COMPACT_VOCAB_U32)
        .collect();

    let mut host_state = model.create_state();
    let mut host_logits = vec![0.0_f32; COMPACT_VOCAB];
    for &tok in &tokens {
        model.forward(&[tok], &mut host_state, &mut host_logits)?;
    }

    let mut device_state = model.create_state();
    device_state.allocate_device(ctx.as_ref(), TEST_MAX_SEQ_LEN)?;
    let mut first_decode_copies = 0_u64;
    let mut final_decode_copies = 0_u64;
    let mut device_final_logits = Vec::new();
    for (pos, &tok) in tokens.iter().enumerate() {
        let (logits, copies) =
            run_single_gpu_decode_step(&ctx, &registry, &model, &weights, &mut device_state, tok)?;
        assert!(
            copies <= 1,
            "DSA decode step at pos={pos} recorded {copies} key buffer copies (expected <= 1)"
        );
        if pos == 1 {
            first_decode_copies = copies;
        }
        if pos + 1 == DSA_TOTAL_STEPS {
            final_decode_copies = copies;
            device_final_logits = logits;
        }
    }
    assert_eq!(
        first_decode_copies, 1,
        "pos=1 must append exactly 1 key row"
    );
    assert_eq!(
        final_decode_copies, first_decode_copies,
        "O(1) DSA key cache must record identical constant copy count at pos=16 as pos=1"
    );
    let decode_diff = max_abs_diff(&device_final_logits, &host_logits);
    assert!(
        decode_diff < PARITY_MAX_ABS_TOL,
        "17-step MLA+DSA GPU decode vs CPU max_abs_diff {decode_diff} >= {PARITY_MAX_ABS_TOL}"
    );

    let mut ref_prefill_state = model.create_state();
    let prefill_tokens = &tokens[..DSA_PREFILL_SPLIT];
    model.forward_batch(prefill_tokens, &mut ref_prefill_state, None)?;

    let mut normed_prefill = vec![0.0_f32; DSA_PREFILL_SPLIT * COMPACT_HIDDEN];
    for (row_idx, &tok) in prefill_tokens.iter().enumerate() {
        let mut emb = vec![0.0_f32; COMPACT_HIDDEN];
        model.word_embeddings.dequant_row(tok as usize, &mut emb);
        let dst = &mut normed_prefill[row_idx * COMPACT_HIDDEN..(row_idx + 1) * COMPACT_HIDDEN];
        model.layers[0].input_layernorm.forward(&emb, dst);
    }

    let mut gpu_prefill_state = model.create_state();
    gpu_prefill_state.allocate_device(ctx.as_ref(), TEST_MAX_SEQ_LEN)?;
    let AttentionModule::Mla(ref mla_layer) = model.layers[0].attention else {
        return Err(flm_common::Error::Config("expected MLA layer".to_owned()));
    };
    let key_dim = DSA_TEST_HEAD_DIM as usize;
    {
        let (LayerState::Mla(dst_cache), LayerState::Mla(src_cache)) = (
            &mut gpu_prefill_state.layers[0],
            &ref_prefill_state.layers[0],
        ) else {
            return Err(flm_common::Error::Config("expected MLA cache".to_owned()));
        };
        let mut unpacked = Vec::new();
        let views = src_cache.token_views(mla_layer.token_dims(), &mut unpacked)?;
        let latent_stride = MLA_KV_LORA_RANK + MLA_QK_ROPE_DIM;
        let mut flat_kv = vec![0.0_f32; DSA_PREFILL_SPLIT * latent_stride];
        for (idx, view) in views.iter().take(DSA_PREFILL_SPLIT).enumerate() {
            let base = idx * latent_stride;
            flat_kv[base..base + MLA_KV_LORA_RANK].copy_from_slice(view.latent);
            flat_kv[base + MLA_KV_LORA_RANK..base + latent_stride].copy_from_slice(view.k_pe);
        }
        let kv_dev = dst_cache
            .device_buffer()
            .ok_or_else(|| flm_common::Error::Compute("missing MLA device KV buffer".to_owned()))?;
        kv_dev.write_at(0, &flat_kv).map_err(compute_err)?;
        for _ in 0..DSA_PREFILL_SPLIT {
            dst_cache.advance();
        }
        assert!(
            dst_cache.indexer_cache.is_none(),
            "GPU prefill state must not rely on host CPU indexer_cache"
        );
        let dsa_k_cache = dst_cache.ensure_device_indexer_k_buffer(ctx.as_ref(), key_dim)?;
        let x_batch_buf = ctx.storage_from(&normed_prefill).map_err(compute_err)?;
        let k_scratch_buf = ctx
            .storage::<f32>(DSA_PREFILL_SPLIT * key_dim)
            .map_err(compute_err)?;
        let mut prefill_cmd = CommandStream::recording(Arc::clone(&ctx)).map_err(compute_err)?;
        mla_layer.prefill_dsa_indexer_keys_gpu(
            &mut prefill_cmd,
            &registry,
            (&x_batch_buf, &k_scratch_buf, dsa_k_cache.as_ref()),
            (0, DSA_PREFILL_SPLIT),
        )?;
        prefill_cmd.submit_and_wait().map_err(compute_err)?;
    }

    let mut hybrid_final_logits = Vec::new();
    for (offset, &tok) in tokens.iter().skip(DSA_PREFILL_SPLIT).enumerate() {
        let pos = DSA_PREFILL_SPLIT + offset;
        let (logits, copies) = run_single_gpu_decode_step(
            &ctx,
            &registry,
            &model,
            &weights,
            &mut gpu_prefill_state,
            tok,
        )?;
        assert_eq!(
            copies, 1,
            "Post-GPU-prefill decode step at pos={pos} must record 1 key row append"
        );
        if pos + 1 == DSA_TOTAL_STEPS {
            hybrid_final_logits = logits;
        }
    }
    let hybrid_diff = max_abs_diff(&hybrid_final_logits, &host_logits);
    assert!(
        hybrid_diff < PARITY_MAX_ABS_TOL,
        "Multi-token GPU prefill_dsa_indexer_keys_gpu -> O(1) GPU decode MLA+DSA max_abs_diff {hybrid_diff} >= {PARITY_MAX_ABS_TOL}"
    );
    Ok(())
}

fn build_moe_fixture(mask: MoeLoraMask) -> flm_common::Result<MoeBlock> {
    const AMP_MOE_PROJ: f32 = 1.0 / 16.0;
    let mut experts = Vec::with_capacity(COMPACT_NUM_EXPERTS);
    for expert_idx in 0..COMPACT_NUM_EXPERTS {
        let seed_base = 0x5000_u64 + (expert_idx as u64) * 8;
        experts.push(ExpertBundle::new(
            expert_idx,
            seeded_quant(COMPACT_HIDDEN, COMPACT_MOE_INTER, seed_base, AMP_MOE_PROJ),
            seeded_quant(
                COMPACT_HIDDEN,
                COMPACT_MOE_INTER,
                seed_base + 1,
                AMP_MOE_PROJ,
            ),
            seeded_quant(
                COMPACT_MOE_INTER,
                COMPACT_HIDDEN,
                seed_base + 2,
                AMP_MOE_PROJ,
            ),
        ));
    }
    let gate_weight = seeded_f32_vec(COMPACT_NUM_EXPERTS * COMPACT_HIDDEN, 0x5501, 0.05);
    let expert_bias = seeded_f32_vec(COMPACT_NUM_EXPERTS, 0x5502, 0.02);
    let mut moe = MoeBlock::new(
        gate_weight,
        expert_bias,
        seeded_quant(COMPACT_HIDDEN, COMPACT_SHARED_INTER, 0x5601, AMP_PROJ),
        seeded_quant(COMPACT_HIDDEN, COMPACT_SHARED_INTER, 0x5602, AMP_PROJ),
        seeded_quant(COMPACT_SHARED_INTER, COMPACT_HIDDEN, 0x5603, AMP_PROJ),
        experts,
    )?;
    if mask.shared {
        let make_shared_lora = |target: &str, in_f: usize, out_f: usize, seed: u64| LoraDelta {
            target: target.to_owned(),
            in_features: in_f,
            out_features: out_f,
            rank: COMPACT_LORA_RANK,
            scale: COMPACT_LORA_SCALE,
            lora_a: seeded_f32_vec(COMPACT_LORA_RANK.saturating_mul(in_f), seed, AMP_LORA),
            lora_b: seeded_f32_vec(
                out_f.saturating_mul(COMPACT_LORA_RANK),
                seed.wrapping_add(1),
                AMP_LORA,
            ),
        };
        moe.set_shared_loras(
            Some(make_shared_lora(
                TARGET_SHARED_UP,
                COMPACT_HIDDEN,
                COMPACT_SHARED_INTER,
                0x5701,
            )),
            Some(make_shared_lora(
                TARGET_SHARED_GATE,
                COMPACT_HIDDEN,
                COMPACT_SHARED_INTER,
                0x5703,
            )),
            Some(make_shared_lora(
                TARGET_SHARED_DOWN,
                COMPACT_SHARED_INTER,
                COMPACT_HIDDEN,
                0x5705,
            )),
        );
    }
    if mask.router || mask.expert {
        const EXPERT_BANK_SCALE: f32 = 8.0;
        let mut bank = PagedExpertLoraBank::new_seeded(
            0,
            COMPACT_HIDDEN,
            COMPACT_NUM_EXPERTS,
            moe.top_k,
            COMPACT_LORA_RANK,
            EXPERT_BANK_SCALE,
            0x5801,
        )?;
        if mask.router {
            bank.router_gate_lora = LoraDelta::new_router_gate(
                TARGET_ROUTER_GATE,
                COMPACT_HIDDEN,
                COMPACT_NUM_EXPERTS,
                ROUTER_GATE_SCALE,
                seeded_f32_vec(COMPACT_LORA_RANK * COMPACT_HIDDEN, 0x5811, 0.8),
                seeded_f32_vec(COMPACT_NUM_EXPERTS * COMPACT_LORA_RANK, 0x5812, 0.8),
            )?;
        } else {
            bank.router_gate_lora.lora_a.fill(0.0);
            bank.router_gate_lora.lora_b.fill(0.0);
        }
        if !mask.expert {
            for adapter in &mut bank.expert_adapters {
                adapter.lora_a.fill(0.0);
                adapter.lora_b.fill(0.0);
            }
        }
        moe.set_paged_lora_bank(Some(bank));
    }
    Ok(moe)
}

fn eval_moe_model_cpu_and_gpu(
    ctx: &Arc<dyn ComputeDevice>,
    registry: &KernelRegistry,
    moe: MoeBlock,
    token_id: u32,
) -> flm_common::Result<(Vec<f32>, Vec<f32>)> {
    let zero_kda = KdaAttention::new(
        KdaProjections {
            q_proj: QuantLinear::zeros(COMPACT_HIDDEN, QWEN_PROJ_DIM),
            k_proj: QuantLinear::zeros(COMPACT_HIDDEN, QWEN_PROJ_DIM),
            v_proj: QuantLinear::zeros(COMPACT_HIDDEN, QWEN_PROJ_DIM),
            f_proj: QuantLinear::zeros(COMPACT_HIDDEN, QWEN_PROJ_DIM),
            b_proj: QuantLinear::zeros(COMPACT_HIDDEN, QWEN_NUM_HEADS),
            g_proj: QuantLinear::zeros(COMPACT_HIDDEN, QWEN_PROJ_DIM),
            o_proj: QuantLinear::zeros(QWEN_PROJ_DIM, COMPACT_HIDDEN),
        },
        KdaCpuWeights {
            q_conv_weight: vec![0.0_f32; QWEN_PROJ_DIM * KDA_CONV_KERNEL_SIZE],
            k_conv_weight: vec![0.0_f32; QWEN_PROJ_DIM * KDA_CONV_KERNEL_SIZE],
            v_conv_weight: vec![0.0_f32; QWEN_PROJ_DIM * KDA_CONV_KERNEL_SIZE],
            a_log: vec![0.0_f32; QWEN_NUM_HEADS],
            dt_bias: vec![0.0_f32; QWEN_PROJ_DIM],
            o_norm: RmsNorm::unity(QWEN_HEAD_DIM),
        },
    );
    let model = build_compact_model(ctx, AttentionModule::Kda(zero_kda), MlpModule::Moe(moe))?;
    let mut host_state = model.create_state();
    let mut host_logits = vec![0.0_f32; COMPACT_VOCAB];
    model.forward(&[token_id], &mut host_state, &mut host_logits)?;

    let weights = GraphWeights::upload_with_residency(&model, ExpertResidency::Static)?;
    let mut device_state = model.create_state();
    device_state.allocate_device(ctx.as_ref(), TEST_MAX_SEQ_LEN)?;
    let (device_logits, _copies) =
        run_single_gpu_decode_step(ctx, registry, &model, &weights, &mut device_state, token_id)?;
    Ok((host_logits, device_logits))
}

#[test]
fn test_moe_record_moe_active_lora_vulkan_and_cpu_parity() -> flm_common::Result<()> {
    with_telemetry_lock(run_moe_record_moe_active_lora_vulkan_and_cpu_parity)
}

fn run_moe_record_moe_active_lora_vulkan_and_cpu_parity() -> flm_common::Result<()> {
    use flm_testkit::tolerance::{TOL_CPU_GPU_F32, TOL_MLX_FORWARD_LOGITS, assert_rel_l2};

    let Some((ctx, registry)) = setup_vulkan()? else {
        return Ok(());
    };
    let token_id = 42_u32;

    let (host_baseline, device_baseline) = eval_moe_model_cpu_and_gpu(
        &ctx,
        &registry,
        build_moe_fixture(MoeLoraMask {
            shared: false,
            router: false,
            expert: false,
        })?,
        token_id,
    )?;
    assert_rel_l2(&device_baseline, &host_baseline, TOL_MLX_FORWARD_LOGITS);

    for (label, mask) in [
        (
            "shared_lora_only",
            MoeLoraMask {
                shared: true,
                router: false,
                expert: false,
            },
        ),
        (
            "router_lora_only",
            MoeLoraMask {
                shared: false,
                router: true,
                expert: false,
            },
        ),
        (
            "expert_lora_only",
            MoeLoraMask {
                shared: false,
                router: false,
                expert: true,
            },
        ),
        (
            "all_moe_loras",
            MoeLoraMask {
                shared: true,
                router: true,
                expert: true,
            },
        ),
    ] {
        let moe = build_moe_fixture(mask)?;
        let (host_logits, device_logits) =
            eval_moe_model_cpu_and_gpu(&ctx, &registry, moe.clone(), token_id)?;
        let diff_vs_base = max_abs_diff(&device_logits, &device_baseline);
        assert!(
            diff_vs_base > MIN_LORA_DIFF,
            "MoE {label} must diverge cleanly from zero-LoRA baseline (max_abs_diff={diff_vs_base})"
        );
        assert_rel_l2(&device_logits, &host_logits, TOL_MLX_FORWARD_LOGITS);

        if mask.shared && mask.router && mask.expert {
            let graph_cpu_dev: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
            let graph_cpu_reg = KernelRegistry::new(Arc::clone(&graph_cpu_dev))?;
            let (_host_ref, graph_cpu_logits) =
                eval_moe_model_cpu_and_gpu(&graph_cpu_dev, &graph_cpu_reg, moe, token_id)?;
            assert_rel_l2(&graph_cpu_logits, &host_logits, TOL_CPU_GPU_F32);
            assert_rel_l2(&graph_cpu_logits, &device_logits, TOL_MLX_FORWARD_LOGITS);
        }
    }
    Ok(())
}

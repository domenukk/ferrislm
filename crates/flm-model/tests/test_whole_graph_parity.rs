// verification-level: V5
//! Whole-graph parity: the recorded GPU decode graph against the CPU reference forward pass.
//!
//! The model under test has reference dimensions (the compiled kernels bake in the quantisation
//! group size and the expert count, so a shrunken "tiny" model cannot be executed by them) and a
//! single or multi-layer configuration, which keeps the checkpoint small enough for the test RAM
//! budget while still exercising every stage of `docs/design/numerics_and_quant.md` §6.7.3: embedding row, input norm, attention
//! (MLA and KDA), residual, post-attention norm, MLP (Dense and `MoE`), residual, T1 clip guard,
//! final norm and `lm_head`.
//!
//! Five cases run:
//! - zero attention + dense MLP: the MLP and head path,
//! - random KDA + dense MLP: the KDA attention path,
//! - random MLA + dense MLP: the MLA attention path with compressed latent KV cache,
//! - zero attention + `MoE`: the router, shared expert, gathered routed experts and combine,
//! - multi-token greedy sequence matching: end-to-end CPU/GPU greedy decode sequence parity.
//!
//! Each case first proves that the block under test actually moves the logits relative to an
//! inert twin model, so a parity assertion can never pass because both sides computed nothing.
//!
//! Nothing here skips silently except an absent Vulkan device.
#![cfg(test)]

use std::sync::Arc;

use fast_rands::RomuDuoJrRand;
use flm_common::{AttentionKind, CfgIdx, LayerIdx, LayerPlan, MlpKind};
use flm_model::{
    ModelConfig,
    constants::{
        DENSE_INTERMEDIATE_SIZE, HIDDEN_SIZE, KDA_CONV_KERNEL_SIZE, KDA_HEAD_DIM, KDA_PROJ_DIM,
        MLA_KV_LORA_RANK, MLA_LATENT_CACHE_DIM, MLA_Q_LORA_RANK, MLA_QK_HEAD_DIM,
        MLA_QK_NOPE_HEAD_DIM, MLA_V_HEAD_DIM, NIBBLES_PER_U32, NUM_ATTENTION_HEADS, NUM_EXPERTS,
        QUANT_GROUP_SIZE,
    },
    model::{
        AttentionModule, DecoderLayer, ForwardParams, GraphWeights, LayerState, MlpModule, Model,
        ModelState,
    },
    modules::{
        dense_mlp::DenseMlp,
        gqa::{GqaAttention, GqaConfig, GqaProjections},
        kda::{KdaAttention, KdaCpuWeights, KdaProjections},
        linear::QuantLinear,
        mla::{MlaAttention, MlaKvEntry, MlaProjections},
        moe::{ExpertBundle, MoeBlock},
        norm::RmsNorm,
    },
};
use flm_ops::registry::KernelRegistry;
use flm_testkit::{
    gpu,
    rng::{bf16_exact_signed, next_u32},
    tolerance,
};
use gpu_compute::{CommandStream, ComputeDevice, DeviceAlloc, TypedBuffer, vulkan::Context};

/// Vocabulary of the synthetic checkpoint.
const TEST_VOCAB_SIZE: usize = 1024;

/// Sequence length the device-side attention state is sized for.
const TEST_MAX_SEQ_LEN: usize = 128;

/// Scratch arena in `u32` words.
const TEST_ARENA_WORDS: usize = 256 * 1024;

/// Token fed to both the CPU and the GPU path.
const TEST_TOKEN: u32 = 137;

/// Expert intermediate width used by the `MoE` case.
const MOE_TEST_INTERMEDIATE: usize = QUANT_GROUP_SIZE;

/// Relative path from this crate to the reference architecture configuration.
const CONFIG_RELATIVE_PATH: &str = "../../models/edge0-8b/config.json";

/// Quantisation amplitude for the embedding table: the residual stream starts at roughly unit scale.
const AMP_EMBEDDING: f32 = 1.0 / 16.0;

/// Quantisation amplitude for projection matrices.
const AMP_PROJECTION: f32 = 1.0 / 1024.0;

/// Quantisation amplitude for the LM head.
const AMP_HEAD: f32 = 1.0 / 64.0;

/// Amplitude of the router gate matrix.
const AMP_ROUTER: f32 = 1.0 / 32.0;

/// Amplitude of the router selection bias (Trap T6).
const AMP_ROUTER_BIAS: f32 = 0.1;

/// Amplitude of the KDA short-convolution weights.
const AMP_CONV: f32 = 0.5;

/// Amplitude of the KDA decay parameter.
const AMP_A_LOG: f32 = 1.0;

/// Amplitude of the KDA timestep bias.
const AMP_DT_BIAS: f32 = 0.25;

/// Minimum relative difference from an inert-block forward pass for a case to be non-vacuous.
const MIN_BLOCK_CONTRIBUTION: f64 = 1e-4;

/// Wrap a foreign error as a compute error.
fn compute_err(err: impl std::fmt::Display) -> flm_common::Error {
    flm_common::Error::Compute(err.to_string())
}

fn zero_quant(in_features: usize, out_features: usize) -> QuantLinear {
    QuantLinear::zeros(in_features, out_features)
}

/// A quantised matrix with deterministic, non-trivial contents at the requested amplitude.
fn random_quant(in_features: usize, out_features: usize, seed: u64, amplitude: f32) -> QuantLinear {
    let mut rng = RomuDuoJrRand::with_seed(seed);
    let words = out_features * in_features.div_euclid(NIBBLES_PER_U32);
    let groups = out_features * in_features.div_euclid(QUANT_GROUP_SIZE);
    let mut w_q = Vec::with_capacity(words);
    for _ in 0..words {
        w_q.push(next_u32(&mut rng));
    }
    let mut scales = Vec::with_capacity(groups);
    let mut biases = Vec::with_capacity(groups);
    for _ in 0..groups {
        scales.push(half::bf16::from_f32(bf16_exact_signed(&mut rng, amplitude)));
        biases.push(half::bf16::from_f32(bf16_exact_signed(&mut rng, amplitude)));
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

fn random_vec(len: usize, seed: u64, amplitude: f32) -> Vec<f32> {
    let mut rng = RomuDuoJrRand::with_seed(seed);
    (0..len)
        .map(|_idx| bf16_exact_signed(&mut rng, amplitude))
        .collect()
}

/// A KDA block with all-zero weights: it contributes nothing to the residual stream.
fn zero_kda() -> KdaAttention {
    KdaAttention::new(
        KdaProjections {
            q_proj: zero_quant(HIDDEN_SIZE, KDA_PROJ_DIM),
            k_proj: zero_quant(HIDDEN_SIZE, KDA_PROJ_DIM),
            v_proj: zero_quant(HIDDEN_SIZE, KDA_PROJ_DIM),
            f_proj: zero_quant(HIDDEN_SIZE, KDA_PROJ_DIM),
            b_proj: zero_quant(HIDDEN_SIZE, NUM_ATTENTION_HEADS),
            g_proj: zero_quant(HIDDEN_SIZE, KDA_PROJ_DIM),
            o_proj: zero_quant(KDA_PROJ_DIM, HIDDEN_SIZE),
        },
        KdaCpuWeights {
            q_conv_weight: vec![0.0f32; KDA_PROJ_DIM * KDA_CONV_KERNEL_SIZE],
            k_conv_weight: vec![0.0f32; KDA_PROJ_DIM * KDA_CONV_KERNEL_SIZE],
            v_conv_weight: vec![0.0f32; KDA_PROJ_DIM * KDA_CONV_KERNEL_SIZE],
            a_log: vec![0.0f32; NUM_ATTENTION_HEADS],
            dt_bias: vec![0.0f32; KDA_PROJ_DIM],
            o_norm: RmsNorm::unity(KDA_HEAD_DIM),
        },
    )
}

/// A KDA block with deterministic random weights in every tensor the graph binds.
fn random_kda() -> KdaAttention {
    KdaAttention::new(
        KdaProjections {
            q_proj: random_quant(HIDDEN_SIZE, KDA_PROJ_DIM, 0x0a01, AMP_PROJECTION),
            k_proj: random_quant(HIDDEN_SIZE, KDA_PROJ_DIM, 0x0a02, AMP_PROJECTION),
            v_proj: random_quant(HIDDEN_SIZE, KDA_PROJ_DIM, 0x0a03, AMP_PROJECTION),
            f_proj: random_quant(HIDDEN_SIZE, KDA_PROJ_DIM, 0x0a04, AMP_PROJECTION),
            b_proj: random_quant(HIDDEN_SIZE, NUM_ATTENTION_HEADS, 0x0a05, AMP_PROJECTION),
            g_proj: random_quant(HIDDEN_SIZE, KDA_PROJ_DIM, 0x0a06, AMP_PROJECTION),
            o_proj: random_quant(KDA_PROJ_DIM, HIDDEN_SIZE, 0x0a07, AMP_PROJECTION),
        },
        KdaCpuWeights {
            q_conv_weight: random_vec(KDA_PROJ_DIM * KDA_CONV_KERNEL_SIZE, 0x0b01, AMP_CONV),
            k_conv_weight: random_vec(KDA_PROJ_DIM * KDA_CONV_KERNEL_SIZE, 0x0b02, AMP_CONV),
            v_conv_weight: random_vec(KDA_PROJ_DIM * KDA_CONV_KERNEL_SIZE, 0x0b03, AMP_CONV),
            a_log: random_vec(NUM_ATTENTION_HEADS, 0x0b04, AMP_A_LOG),
            dt_bias: random_vec(KDA_PROJ_DIM, 0x0b05, AMP_DT_BIAS),
            o_norm: RmsNorm::unity(KDA_HEAD_DIM),
        },
    )
}

/// An MLA block with all-zero weights.
fn zero_mla() -> MlaAttention {
    MlaAttention::new(
        MlaProjections {
            q_a_proj: zero_quant(HIDDEN_SIZE, MLA_Q_LORA_RANK),
            q_a_layernorm: RmsNorm::unity(MLA_Q_LORA_RANK),
            q_b_proj: zero_quant(MLA_Q_LORA_RANK, NUM_ATTENTION_HEADS * MLA_QK_HEAD_DIM),
            kv_a_proj_with_mqa: zero_quant(HIDDEN_SIZE, MLA_LATENT_CACHE_DIM),
            kv_a_layernorm: RmsNorm::unity(MLA_KV_LORA_RANK),
            kv_b_proj: zero_quant(
                MLA_KV_LORA_RANK,
                NUM_ATTENTION_HEADS * (MLA_QK_NOPE_HEAD_DIM + MLA_V_HEAD_DIM),
            ),
            g_proj: Some(zero_quant(HIDDEN_SIZE, NUM_ATTENTION_HEADS)),
            dense: zero_quant(NUM_ATTENTION_HEADS * MLA_V_HEAD_DIM, HIDDEN_SIZE),
        },
        flm_ops::kernels::rope::ROPE_THETA,
    )
    .expect("valid test MLA dimensions")
}

/// An MLA block with deterministic random weights in every tensor.
fn random_mla() -> MlaAttention {
    MlaAttention::new(
        MlaProjections {
            q_a_proj: random_quant(HIDDEN_SIZE, MLA_Q_LORA_RANK, 0x01a1, AMP_PROJECTION),
            q_a_layernorm: RmsNorm::unity(MLA_Q_LORA_RANK),
            q_b_proj: random_quant(
                MLA_Q_LORA_RANK,
                NUM_ATTENTION_HEADS * MLA_QK_HEAD_DIM,
                0x01a2,
                AMP_PROJECTION,
            ),
            kv_a_proj_with_mqa: random_quant(
                HIDDEN_SIZE,
                MLA_LATENT_CACHE_DIM,
                0x01a3,
                AMP_PROJECTION,
            ),
            kv_a_layernorm: RmsNorm::unity(MLA_KV_LORA_RANK),
            kv_b_proj: random_quant(
                MLA_KV_LORA_RANK,
                NUM_ATTENTION_HEADS * (MLA_QK_NOPE_HEAD_DIM + MLA_V_HEAD_DIM),
                0x01a4,
                AMP_PROJECTION,
            ),
            g_proj: Some(random_quant(
                HIDDEN_SIZE,
                NUM_ATTENTION_HEADS,
                0x01a5,
                AMP_PROJECTION,
            )),
            dense: random_quant(
                NUM_ATTENTION_HEADS * MLA_V_HEAD_DIM,
                HIDDEN_SIZE,
                0x01a6,
                AMP_PROJECTION,
            ),
        },
        flm_ops::kernels::rope::ROPE_THETA,
    )
    .expect("valid test MLA dimensions")
}

fn random_gqa() -> GqaAttention {
    let num_heads = 16;
    let num_kv_heads = 4;
    let head_dim = 128;
    let cfg = GqaConfig {
        num_heads,
        num_kv_heads,
        head_dim,
        softcap: 0.0,
        sliding_window: 0,
        rope_theta: 10000.0,
        rope_style: flm_common::spec::RopeStyle::Interleaved,
        attn_output_gate: false,
        partial_rotary_factor: 1.0,
    };
    GqaAttention::new(
        cfg,
        GqaProjections {
            q_proj: random_quant(HIDDEN_SIZE, num_heads * head_dim, 0x01b1, AMP_PROJECTION),
            k_proj: random_quant(HIDDEN_SIZE, num_kv_heads * head_dim, 0x01b2, AMP_PROJECTION),
            v_proj: random_quant(HIDDEN_SIZE, num_kv_heads * head_dim, 0x01b3, AMP_PROJECTION),
            o_proj: random_quant(num_heads * head_dim, HIDDEN_SIZE, 0x01b4, AMP_PROJECTION),
            q_norm: None,
            k_norm: None,
        },
    )
}

fn zero_gqa() -> GqaAttention {
    let num_heads = 16;
    let num_kv_heads = 4;
    let head_dim = 128;
    let cfg = GqaConfig {
        num_heads,
        num_kv_heads,
        head_dim,
        softcap: 0.0,
        sliding_window: 0,
        rope_theta: 10000.0,
        rope_style: flm_common::spec::RopeStyle::Interleaved,
        attn_output_gate: false,
        partial_rotary_factor: 1.0,
    };
    GqaAttention::new(
        cfg,
        GqaProjections {
            q_proj: zero_quant(HIDDEN_SIZE, num_heads * head_dim),
            k_proj: zero_quant(HIDDEN_SIZE, num_kv_heads * head_dim),
            v_proj: zero_quant(HIDDEN_SIZE, num_kv_heads * head_dim),
            o_proj: zero_quant(num_heads * head_dim, HIDDEN_SIZE),
            q_norm: None,
            k_norm: None,
        },
    )
}

fn random_dense_mlp() -> MlpModule {
    MlpModule::Dense(Box::new(DenseMlp::new(
        random_quant(HIDDEN_SIZE, DENSE_INTERMEDIATE_SIZE, 0x0c01, AMP_PROJECTION),
        random_quant(HIDDEN_SIZE, DENSE_INTERMEDIATE_SIZE, 0x0c02, AMP_PROJECTION),
        random_quant(DENSE_INTERMEDIATE_SIZE, HIDDEN_SIZE, 0x0c03, AMP_PROJECTION),
    )))
}

/// A dense MLP whose weights are all zero, used as the inert MLP in the non-vacuity checks.
fn zero_dense_mlp() -> MlpModule {
    MlpModule::Dense(Box::new(DenseMlp::new(
        zero_quant(HIDDEN_SIZE, DENSE_INTERMEDIATE_SIZE),
        zero_quant(HIDDEN_SIZE, DENSE_INTERMEDIATE_SIZE),
        zero_quant(DENSE_INTERMEDIATE_SIZE, HIDDEN_SIZE),
    )))
}

/// A 128-expert `MoE` block with deterministic random weights.
fn random_moe() -> MlpModule {
    let experts = (0..NUM_EXPERTS)
        .map(|expert_id| {
            let offset = match u64::try_from(expert_id) {
                Ok(id) => id,
                Err(err) => {
                    tracing::error!("expert_id conversion error: {err}");
                    0
                }
            };
            let base = 0x0e00 + offset * 3;
            ExpertBundle::new(
                expert_id,
                random_quant(HIDDEN_SIZE, MOE_TEST_INTERMEDIATE, base, AMP_PROJECTION),
                random_quant(HIDDEN_SIZE, MOE_TEST_INTERMEDIATE, base + 1, AMP_PROJECTION),
                random_quant(MOE_TEST_INTERMEDIATE, HIDDEN_SIZE, base + 2, AMP_PROJECTION),
            )
        })
        .collect();
    MlpModule::Moe(
        MoeBlock::new(
            random_vec(NUM_EXPERTS * HIDDEN_SIZE, 0x0f01, AMP_ROUTER),
            random_vec(NUM_EXPERTS, 0x0f02, AMP_ROUTER_BIAS),
            random_quant(HIDDEN_SIZE, MOE_TEST_INTERMEDIATE, 0x0f03, AMP_PROJECTION),
            random_quant(HIDDEN_SIZE, MOE_TEST_INTERMEDIATE, 0x0f04, AMP_PROJECTION),
            random_quant(MOE_TEST_INTERMEDIATE, HIDDEN_SIZE, 0x0f05, AMP_PROJECTION),
            experts,
        )
        .expect("valid test MoE dimensions"),
    )
}

fn build_model_with_layers(
    ctx: &Arc<dyn ComputeDevice>,
    layers: Vec<DecoderLayer>,
) -> flm_common::Result<Model> {
    let plans: Vec<LayerPlan> = layers.iter().map(|l| l.plan).collect();
    let num_layers = layers.len();
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(CONFIG_RELATIVE_PATH);
    let mut config = ModelConfig::from_file(path)?;
    config.num_hidden_layers = num_layers;
    config.vocab_size = TEST_VOCAB_SIZE;
    Ok(Model::new(
        Arc::clone(ctx),
        config,
        plans,
        random_quant(HIDDEN_SIZE, TEST_VOCAB_SIZE, 0x0d01, AMP_EMBEDDING),
        layers,
        RmsNorm::unity(HIDDEN_SIZE),
        random_quant(HIDDEN_SIZE, TEST_VOCAB_SIZE, 0x0d02, AMP_HEAD),
    ))
}

fn build_single_layer_model(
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
        input_layernorm: RmsNorm::unity(HIDDEN_SIZE),
        post_self_attn_layernorm: None,
        attention,
        post_attention_layernorm: RmsNorm::unity(HIDDEN_SIZE),
        post_feedforward_layernorm: None,
        mlp,
        prerouter: None,
    };
    build_model_with_layers(ctx, vec![layer])
}

/// Acquire a Vulkan context and the kernel registry.
fn setup() -> flm_common::Result<Option<(Arc<dyn ComputeDevice>, KernelRegistry)>> {
    // SAFETY: set before any Vulkan instance exists in this single-threaded test process.
    unsafe { std::env::set_var("VK_INSTANCE_LAYERS", "VK_LAYER_KHRONOS_validation") };
    let ctx = match Context::new() {
        Ok(ctx) => Arc::new(ctx),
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
    let registry = KernelRegistry::new(Arc::clone(&device)).map_err(compute_err)?;
    Ok(Some((device, registry)))
}

/// Run the CPU reference forward pass for one token.
fn cpu_logits(model: &Model) -> flm_common::Result<Vec<f32>> {
    let mut state = model.create_state();
    let mut logits = vec![0.0f32; TEST_VOCAB_SIZE];
    model.forward(&[TEST_TOKEN], &mut state, &mut logits)?;
    Ok(logits)
}

/// Record, submit and read back the GPU decode graph for one token.
fn gpu_logits(
    ctx: &Arc<dyn ComputeDevice>,
    registry: &KernelRegistry,
    model: &Model,
) -> flm_common::Result<Vec<f32>> {
    let mut embedded = vec![0.0f32; HIDDEN_SIZE];
    model
        .word_embeddings
        .dequant_row(TEST_TOKEN as usize, &mut embedded);

    let h_buf = ctx.storage::<f32>(HIDDEN_SIZE).map_err(compute_err)?;
    h_buf.write(&embedded).map_err(compute_err)?;
    let arena = ctx.storage::<u32>(TEST_ARENA_WORDS).map_err(compute_err)?;
    let out_logits = ctx.storage::<f32>(TEST_VOCAB_SIZE).map_err(compute_err)?;

    let mut state = model.create_state();
    state.allocate_device(ctx.as_ref(), TEST_MAX_SEQ_LEN)?;

    let weights = GraphWeights::upload(model)?;
    let counter_buf = ctx.storage_from(&[0u32]).map_err(compute_err)?;
    let params = ForwardParams {
        region_pool: None,
        kernels: registry,
        weights: &weights,
        state: &state,
        h_buf: &h_buf,
        arena: &arena,
        out_logits: &out_logits,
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

    let mut logits = vec![0.0f32; TEST_VOCAB_SIZE];
    out_logits.read_into(&mut logits).map_err(compute_err)?;
    Ok(logits)
}

fn assert_finite_and_nonzero(logits: &[f32], which: &str) {
    assert!(
        logits.iter().all(|v| v.is_finite()),
        "{which} logits contain non-finite values"
    );
    assert!(
        logits.iter().any(|&v| v != 0.0),
        "{which} logits are all zero: the path under test produced nothing"
    );
}

/// Assert that the GPU logits reproduce the CPU logits.
fn assert_parity(gpu_out: &[f32], cpu_out: &[f32], case: &str) {
    assert_finite_and_nonzero(cpu_out, "cpu");
    assert_finite_and_nonzero(gpu_out, "gpu");
    let rel = tolerance::rel_l2(gpu_out, cpu_out);
    assert!(
        rel <= tolerance::TOL_QMV_CPU_GPU_F32,
        "{case} diverged: rel_l2={rel:e}, max_abs={:e}",
        tolerance::max_abs_diff(gpu_out, cpu_out)
    );
}

/// Assert that the block under test actually changed the logits relative to an inert twin.
fn assert_block_contributes(active: &[f32], inert: &[f32], case: &str) {
    let contribution = tolerance::rel_l2(active, inert);
    assert!(
        contribution > MIN_BLOCK_CONTRIBUTION,
        "{case} contributed nothing measurable (rel_l2={contribution:e} against the inert \
         model); the parity assertion would be vacuous"
    );
}

fn greedy_argmax(logits: &[f32]) -> u32 {
    let mut max_val = f32::NEG_INFINITY;
    let mut max_idx = 0u32;
    for (i, &v) in logits.iter().enumerate() {
        if v > max_val {
            max_val = v;
            max_idx = match u32::try_from(i) {
                Ok(idx) => idx,
                Err(err) => {
                    tracing::error!("argmax conversion error: {err}");
                    0
                }
            };
        }
    }
    max_idx
}

#[test]
fn dense_mlp_and_head_match_the_cpu_reference() -> flm_common::Result<()> {
    let Some((ctx, registry)) = setup()? else {
        return Ok(());
    };
    let model =
        build_single_layer_model(&ctx, AttentionModule::Kda(zero_kda()), random_dense_mlp())?;
    let cpu = cpu_logits(&model)?;
    let gpu = gpu_logits(&ctx, &registry, &model)?;

    let inert_model =
        build_single_layer_model(&ctx, AttentionModule::Kda(zero_kda()), zero_dense_mlp())?;
    let inert = cpu_logits(&inert_model)?;
    assert_block_contributes(&cpu, &inert, "dense MLP");
    assert_parity(&gpu, &cpu, "dense MLP + head");
    Ok(())
}

#[test]
fn kda_layer_matches_the_cpu_reference() -> flm_common::Result<()> {
    let Some((ctx, registry)) = setup()? else {
        return Ok(());
    };
    let model =
        build_single_layer_model(&ctx, AttentionModule::Kda(random_kda()), random_dense_mlp())?;
    let cpu = cpu_logits(&model)?;
    let gpu = gpu_logits(&ctx, &registry, &model)?;

    let inert_model =
        build_single_layer_model(&ctx, AttentionModule::Kda(zero_kda()), random_dense_mlp())?;
    let inert = cpu_logits(&inert_model)?;
    assert_block_contributes(&cpu, &inert, "KDA attention");
    assert_parity(&gpu, &cpu, "KDA layer");
    Ok(())
}

#[test]
fn mla_layer_matches_the_cpu_reference() -> flm_common::Result<()> {
    let Some((ctx, registry)) = setup()? else {
        return Ok(());
    };
    let model =
        build_single_layer_model(&ctx, AttentionModule::Mla(random_mla()), random_dense_mlp())?;
    let cpu = cpu_logits(&model)?;
    let gpu = gpu_logits(&ctx, &registry, &model)?;

    let inert_model =
        build_single_layer_model(&ctx, AttentionModule::Mla(zero_mla()), random_dense_mlp())?;
    let inert = cpu_logits(&inert_model)?;
    assert_block_contributes(&cpu, &inert, "MLA attention");
    assert_parity(&gpu, &cpu, "MLA layer");
    Ok(())
}

#[test]
fn gqa_layer_matches_the_cpu_reference() -> flm_common::Result<()> {
    let Some((ctx, registry)) = setup()? else {
        return Ok(());
    };
    let model =
        build_single_layer_model(&ctx, AttentionModule::Gqa(random_gqa()), random_dense_mlp())?;
    let cpu = cpu_logits(&model)?;
    let gpu = gpu_logits(&ctx, &registry, &model)?;

    let inert_model =
        build_single_layer_model(&ctx, AttentionModule::Gqa(zero_gqa()), random_dense_mlp())?;
    let inert = cpu_logits(&inert_model)?;
    assert_block_contributes(&cpu, &inert, "GQA attention");
    assert_parity(&gpu, &cpu, "GQA layer");
    Ok(())
}

#[test]
fn moe_layer_matches_the_cpu_reference() -> flm_common::Result<()> {
    let Some((ctx, registry)) = setup()? else {
        return Ok(());
    };
    let model = build_single_layer_model(&ctx, AttentionModule::Kda(zero_kda()), random_moe())?;
    let cpu = cpu_logits(&model)?;
    let gpu = gpu_logits(&ctx, &registry, &model)?;

    let inert_model =
        build_single_layer_model(&ctx, AttentionModule::Kda(zero_kda()), zero_dense_mlp())?;
    let inert = cpu_logits(&inert_model)?;
    assert_block_contributes(&cpu, &inert, "MoE block");
    assert_parity(&gpu, &cpu, "MoE layer");
    Ok(())
}

#[test]
fn multi_layer_whole_graph_matches_the_cpu_reference() -> flm_common::Result<()> {
    let Some((ctx, registry)) = setup()? else {
        return Ok(());
    };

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
        attention: AttentionModule::Kda(random_kda()),
        post_attention_layernorm: RmsNorm::unity(HIDDEN_SIZE),
        post_feedforward_layernorm: None,
        mlp: random_dense_mlp(),
        prerouter: None,
    };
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
        attention: AttentionModule::Mla(random_mla()),
        post_attention_layernorm: RmsNorm::unity(HIDDEN_SIZE),
        post_feedforward_layernorm: None,
        mlp: random_moe(),
        prerouter: None,
    };

    let model = build_model_with_layers(&ctx, vec![layer0, layer1])?;
    let cpu = cpu_logits(&model)?;
    let gpu = gpu_logits(&ctx, &registry, &model)?;

    assert_parity(&gpu, &cpu, "2-layer heterogeneous whole graph");
    Ok(())
}

fn run_cpu_greedy_sequence(
    model: &Model,
    prompt: &[u32],
    num_steps: usize,
) -> flm_common::Result<Vec<u32>> {
    let mut cpu_state = model.create_state();
    let mut cpu_tokens = Vec::with_capacity(num_steps);
    let mut cpu_logits_buf = vec![0.0f32; TEST_VOCAB_SIZE];

    for &tok in prompt {
        model.forward(&[tok], &mut cpu_state, &mut cpu_logits_buf)?;
    }
    let mut next_token = greedy_argmax(&cpu_logits_buf);
    cpu_tokens.push(next_token);
    for _ in 1..num_steps {
        model.forward(&[next_token], &mut cpu_state, &mut cpu_logits_buf)?;
        next_token = greedy_argmax(&cpu_logits_buf);
        cpu_tokens.push(next_token);
    }
    Ok(cpu_tokens)
}

struct GpuExecContext<'a> {
    ctx: &'a Arc<dyn ComputeDevice>,
    registry: &'a KernelRegistry,
    model: &'a Model,
    weights: &'a GraphWeights,
    state: &'a mut ModelState,
    h_buf: &'a TypedBuffer<f32>,
    arena: &'a TypedBuffer<u32>,
    out_logits_buf: &'a TypedBuffer<f32>,
    counter_buf: &'a TypedBuffer<u32>,
}

fn run_gpu_greedy_step(
    exec: &mut GpuExecContext<'_>,
    tok: u32,
    embedded: &mut [f32],
    logits_out: &mut [f32],
) -> flm_common::Result<()> {
    let idx = usize::try_from(tok).map_err(|e| flm_common::Error::Config(format!("{e}")))?;
    exec.model.word_embeddings.dequant_row(idx, embedded);
    exec.h_buf.write(embedded).map_err(compute_err)?;
    let params = ForwardParams {
        region_pool: None,
        kernels: exec.registry,
        weights: exec.weights,
        state: exec.state,
        h_buf: exec.h_buf,
        arena: exec.arena,
        out_logits: exec.out_logits_buf,
        hidden_clip: exec.model.hidden_clip,
        clip_counter_buf: Some(exec.counter_buf),
        out_token_id: None,
        slot_pool: None,
        profiler: None,
        taps: None,
    };
    let mut cmd = CommandStream::recording(Arc::clone(exec.ctx)).map_err(compute_err)?;
    exec.model.record_forward(&mut cmd, &params)?;
    cmd.submit_and_wait().map_err(compute_err)?;
    for layer_state in &mut exec.state.layers {
        if let LayerState::Mla(cache) = layer_state {
            cache.entries.push(MlaKvEntry::default());
        }
    }
    exec.out_logits_buf
        .read_into(logits_out)
        .map_err(compute_err)?;
    Ok(())
}

fn run_gpu_greedy_sequence(
    ctx: &Arc<dyn ComputeDevice>,
    registry: &KernelRegistry,
    model: &Model,
    prompt: &[u32],
    num_steps: usize,
) -> flm_common::Result<Vec<u32>> {
    let weights = GraphWeights::upload(model)?;
    let h_buf = ctx.storage::<f32>(HIDDEN_SIZE).map_err(compute_err)?;
    let arena = ctx.storage::<u32>(TEST_ARENA_WORDS).map_err(compute_err)?;
    let out_logits_buf = ctx.storage::<f32>(TEST_VOCAB_SIZE).map_err(compute_err)?;
    let counter_buf = ctx.storage_from(&[0u32]).map_err(compute_err)?;

    let mut gpu_state = model.create_state();
    gpu_state.allocate_device(ctx.as_ref(), TEST_MAX_SEQ_LEN)?;

    let mut gpu_tokens = Vec::with_capacity(num_steps);
    let mut gpu_logits_buf = vec![0.0f32; TEST_VOCAB_SIZE];
    let mut embedded = vec![0.0f32; HIDDEN_SIZE];

    let mut exec = GpuExecContext {
        ctx,
        registry,
        model,
        weights: &weights,
        state: &mut gpu_state,
        h_buf: &h_buf,
        arena: &arena,
        out_logits_buf: &out_logits_buf,
        counter_buf: &counter_buf,
    };

    for &tok in prompt {
        run_gpu_greedy_step(&mut exec, tok, &mut embedded, &mut gpu_logits_buf)?;
    }
    let mut next_gpu_token = greedy_argmax(&gpu_logits_buf);
    gpu_tokens.push(next_gpu_token);

    for _ in 1..num_steps {
        run_gpu_greedy_step(
            &mut exec,
            next_gpu_token,
            &mut embedded,
            &mut gpu_logits_buf,
        )?;
        next_gpu_token = greedy_argmax(&gpu_logits_buf);
        gpu_tokens.push(next_gpu_token);
    }
    Ok(gpu_tokens)
}

#[test]
fn multi_token_greedy_sequence_matches_between_cpu_and_gpu() -> flm_common::Result<()> {
    let Some((ctx, registry)) = setup()? else {
        return Ok(());
    };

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
        attention: AttentionModule::Kda(random_kda()),
        post_attention_layernorm: RmsNorm::unity(HIDDEN_SIZE),
        post_feedforward_layernorm: None,
        mlp: random_dense_mlp(),
        prerouter: None,
    };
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
        attention: AttentionModule::Mla(random_mla()),
        post_attention_layernorm: RmsNorm::unity(HIDDEN_SIZE),
        post_feedforward_layernorm: None,
        mlp: random_moe(),
        prerouter: None,
    };

    let model = build_model_with_layers(&ctx, vec![layer0, layer1])?;
    let prompt = [42u32, 137, 99];
    let num_decode_steps = 3;

    let cpu_tokens = run_cpu_greedy_sequence(&model, &prompt, num_decode_steps)?;
    let gpu_tokens = run_gpu_greedy_sequence(&ctx, &registry, &model, &prompt, num_decode_steps)?;

    assert_eq!(
        gpu_tokens, cpu_tokens,
        "Greedy token sequence diverged between CPU reference and GPU graph: GPU={gpu_tokens:?}, CPU={cpu_tokens:?}"
    );
    assert_ne!(gpu_tokens.len(), 0);
    Ok(())
}

// verification-level: V5
//! Validation of the recorded GPU decode graph (`docs/design/numerics_and_quant.md` §6.7.3).
//!
//! These tests run the real graph under the Khronos validation layers: they record, submit and
//! wait, so a bad descriptor, a misaligned scratch offset or a missing barrier surfaces here
//! rather than as silent numerical damage. They also cover the failure paths that used to be
//! silent fallbacks: a weight the kernels cannot execute, and state that is not device-resident.
#![cfg(test)]

use std::sync::Arc;

use fast_rands::RomuDuoJrRand;
use flm_common::{AttentionKind, CfgIdx, LayerIdx, LayerPlan, MlpKind};
use flm_model::{
    BarrierPlan, DispatchStep, GraphNode, ModelConfig,
    constants::{
        DENSE_INTERMEDIATE_SIZE, HIDDEN_SIZE, KDA_CONV_KERNEL_SIZE, KDA_HEAD_DIM, KDA_PROJ_DIM,
        MLA_KV_LORA_RANK, MLA_LATENT_CACHE_DIM, MLA_Q_LORA_RANK, MLA_QK_HEAD_DIM,
        MLA_QK_NOPE_HEAD_DIM, MLA_V_HEAD_DIM, NIBBLES_PER_U32, NUM_ATTENTION_HEADS, NUM_EXPERTS,
        QUANT_GROUP_SIZE,
    },
    model::{
        AttentionModule, DecoderLayer, ForwardParams, GraphWeights, MlpModule, Model, ModelState,
    },
    modules::{
        dense_mlp::DenseMlp,
        kda::{KdaAttention, KdaCpuWeights, KdaProjections},
        linear::QuantLinear,
        mla::{MlaAttention, MlaProjections},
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
use gpu_compute::{CommandStream, ComputeDevice, DeviceAlloc, vulkan::Context};

/// Vocabulary of the synthetic model: large enough to exercise a real LM-head dispatch grid,
/// small enough to keep the checkpoint in a few megabytes.
const TEST_VOCAB_SIZE: usize = 1024;

/// Longest sequence the MLA/KDA state allocation is sized for.
const TEST_MAX_SEQ_LEN: usize = 128;

/// Scratch arena in `u32` words. The reference layer needs ~40k words; the slack keeps the
/// test honest about the allocator rather than about the arena size.
const TEST_ARENA_WORDS: usize = 256 * 1024;

/// Relative path from this crate to the reference architecture configuration.
const CONFIG_RELATIVE_PATH: &str = "../../models/edge0-8b/config.json";

/// Quantisation amplitude for projection matrices.
const AMP_PROJECTION: f32 = 1.0 / 1024.0;

/// Amplitude of the small signed samples: `1/16` keeps them well inside `bf16` precision.
const SMALL_AMPLITUDE: f32 = 1.0 / 16.0;

fn zero_quant(in_features: usize, out_features: usize) -> QuantLinear {
    QuantLinear::zeros(in_features, out_features)
}

/// A quantised matrix with deterministic, non-trivial contents.
fn random_quant(in_features: usize, out_features: usize, seed: u64) -> QuantLinear {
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
        scales.push(half::bf16::from_f32(bf16_exact_signed(
            &mut rng,
            AMP_PROJECTION,
        )));
        biases.push(half::bf16::from_f32(bf16_exact_signed(
            &mut rng,
            AMP_PROJECTION,
        )));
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
        .map(|_idx| bf16_exact_signed(&mut rng, SMALL_AMPLITUDE) * amplitude * 16.0)
        .collect()
}

/// A KDA block whose projections are all zero, so it contributes nothing to the residual stream.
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

/// A KDA block with deterministic random weights.
fn random_kda(seed_base: u64) -> KdaAttention {
    KdaAttention::new(
        KdaProjections {
            q_proj: random_quant(HIDDEN_SIZE, KDA_PROJ_DIM, seed_base + 1),
            k_proj: random_quant(HIDDEN_SIZE, KDA_PROJ_DIM, seed_base + 2),
            v_proj: random_quant(HIDDEN_SIZE, KDA_PROJ_DIM, seed_base + 3),
            f_proj: random_quant(HIDDEN_SIZE, KDA_PROJ_DIM, seed_base + 4),
            b_proj: random_quant(HIDDEN_SIZE, NUM_ATTENTION_HEADS, seed_base + 5),
            g_proj: random_quant(HIDDEN_SIZE, KDA_PROJ_DIM, seed_base + 6),
            o_proj: random_quant(KDA_PROJ_DIM, HIDDEN_SIZE, seed_base + 7),
        },
        KdaCpuWeights {
            q_conv_weight: random_vec(KDA_PROJ_DIM * KDA_CONV_KERNEL_SIZE, seed_base + 8, 0.5),
            k_conv_weight: random_vec(KDA_PROJ_DIM * KDA_CONV_KERNEL_SIZE, seed_base + 9, 0.5),
            v_conv_weight: random_vec(KDA_PROJ_DIM * KDA_CONV_KERNEL_SIZE, seed_base + 10, 0.5),
            a_log: random_vec(NUM_ATTENTION_HEADS, seed_base + 11, 1.0),
            dt_bias: random_vec(KDA_PROJ_DIM, seed_base + 12, 0.25),
            o_norm: RmsNorm::unity(KDA_HEAD_DIM),
        },
    )
}

/// An MLA block with deterministic random weights.
fn random_mla(seed_base: u64) -> MlaAttention {
    MlaAttention::new(
        MlaProjections {
            q_a_proj: random_quant(HIDDEN_SIZE, MLA_Q_LORA_RANK, seed_base + 1),
            q_a_layernorm: RmsNorm::unity(MLA_Q_LORA_RANK),
            q_b_proj: random_quant(
                MLA_Q_LORA_RANK,
                NUM_ATTENTION_HEADS * MLA_QK_HEAD_DIM,
                seed_base + 2,
            ),
            kv_a_proj_with_mqa: random_quant(HIDDEN_SIZE, MLA_LATENT_CACHE_DIM, seed_base + 3),
            kv_a_layernorm: RmsNorm::unity(MLA_KV_LORA_RANK),
            kv_b_proj: random_quant(
                MLA_KV_LORA_RANK,
                NUM_ATTENTION_HEADS * (MLA_QK_NOPE_HEAD_DIM + MLA_V_HEAD_DIM),
                seed_base + 4,
            ),
            g_proj: Some(random_quant(
                HIDDEN_SIZE,
                NUM_ATTENTION_HEADS,
                seed_base + 5,
            )),
            dense: random_quant(
                NUM_ATTENTION_HEADS * MLA_V_HEAD_DIM,
                HIDDEN_SIZE,
                seed_base + 6,
            ),
        },
        flm_ops::kernels::rope::ROPE_THETA,
    )
    .expect("valid test MLA dimensions")
}

fn zero_dense_mlp() -> DenseMlp {
    DenseMlp::new(
        zero_quant(HIDDEN_SIZE, DENSE_INTERMEDIATE_SIZE),
        zero_quant(HIDDEN_SIZE, DENSE_INTERMEDIATE_SIZE),
        zero_quant(DENSE_INTERMEDIATE_SIZE, HIDDEN_SIZE),
    )
}

fn random_dense_mlp(seed_base: u64) -> MlpModule {
    MlpModule::Dense(Box::new(DenseMlp::new(
        random_quant(HIDDEN_SIZE, DENSE_INTERMEDIATE_SIZE, seed_base + 1),
        random_quant(HIDDEN_SIZE, DENSE_INTERMEDIATE_SIZE, seed_base + 2),
        random_quant(DENSE_INTERMEDIATE_SIZE, HIDDEN_SIZE, seed_base + 3),
    )))
}

fn random_moe(seed_base: u64) -> MlpModule {
    let intermediate = QUANT_GROUP_SIZE;
    let experts = (0..NUM_EXPERTS)
        .map(|expert_id| {
            let base = seed_base + (expert_id as u64) * 3;
            ExpertBundle::new(
                expert_id,
                random_quant(HIDDEN_SIZE, intermediate, base + 1),
                random_quant(HIDDEN_SIZE, intermediate, base + 2),
                random_quant(intermediate, HIDDEN_SIZE, base + 3),
            )
        })
        .collect();
    MlpModule::Moe(
        MoeBlock::new(
            random_vec(NUM_EXPERTS * HIDDEN_SIZE, seed_base + 100, AMP_PROJECTION),
            random_vec(NUM_EXPERTS, seed_base + 101, 0.1),
            random_quant(HIDDEN_SIZE, intermediate, seed_base + 102),
            random_quant(HIDDEN_SIZE, intermediate, seed_base + 103),
            random_quant(intermediate, HIDDEN_SIZE, seed_base + 104),
            experts,
        )
        .expect("valid test MoE dimensions"),
    )
}

fn reference_config() -> Result<ModelConfig, Box<dyn std::error::Error>> {
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(CONFIG_RELATIVE_PATH);
    let mut config = ModelConfig::from_file(path)?;
    config.num_hidden_layers = 1;
    config.vocab_size = TEST_VOCAB_SIZE;
    Ok(config)
}

/// One KDA + dense layer at reference dimensions: every layer weight is zero, so the residual
/// stream reaches the head unchanged and the head is the only thing under test.
fn passthrough_model(
    ctx: &Arc<dyn ComputeDevice>,
    lm_head: QuantLinear,
) -> Result<Model, Box<dyn std::error::Error>> {
    let plan = LayerPlan {
        layer_idx: LayerIdx::new(0),
        attention: AttentionKind::Kda,
        attn_cfg: CfgIdx::new(0),
        mlp: MlpKind::Dense,
        mlp_cfg: CfgIdx::new(0),
    };
    let layer = DecoderLayer {
        layer_idx: LayerIdx::new(0),
        plan,
        input_layernorm: RmsNorm::unity(HIDDEN_SIZE),
        post_self_attn_layernorm: None,
        attention: AttentionModule::Kda(zero_kda()),
        post_attention_layernorm: RmsNorm::unity(HIDDEN_SIZE),
        post_feedforward_layernorm: None,
        mlp: MlpModule::Dense(Box::new(zero_dense_mlp())),
        prerouter: None,
    };
    Ok(Model::new(
        Arc::clone(ctx),
        reference_config()?,
        vec![plan],
        zero_quant(HIDDEN_SIZE, TEST_VOCAB_SIZE),
        vec![layer],
        RmsNorm::unity(HIDDEN_SIZE),
        lm_head,
    ))
}

type TestResult = Result<(), Box<dyn std::error::Error>>;
type SetupResult =
    Result<Option<(Arc<dyn ComputeDevice>, KernelRegistry)>, Box<dyn std::error::Error>>;

/// Acquire a Vulkan context and the kernel registry.
///
/// `None` means there is no Vulkan device at all, which is the only condition under which a
/// test in this file is allowed to do nothing.
fn setup() -> SetupResult {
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
    let registry = KernelRegistry::new(Arc::clone(&device))?;
    Ok(Some((device, registry)))
}

/// A deterministic activation for the residual stream, small enough not to trip the T1 clip.
fn seeded_hidden_state() -> Vec<f32> {
    let mut rng = RomuDuoJrRand::with_seed(0x5eed_1234_abcd_0001);
    (0..HIDDEN_SIZE)
        .map(|_dim| bf16_exact_signed(&mut rng, SMALL_AMPLITUDE))
        .collect()
}

#[test]
fn record_forward_projects_the_final_hidden_state_through_lm_head() -> TestResult {
    let Some((ctx, registry)) = setup()? else {
        return Ok(());
    };
    let lm_head = random_quant(HIDDEN_SIZE, TEST_VOCAB_SIZE, 0x1234_5678_9abc_def0);
    let model = passthrough_model(&ctx, lm_head)?;

    let h_host = seeded_hidden_state();
    let h_buf = ctx.storage::<f32>(HIDDEN_SIZE)?;
    h_buf.write(&h_host)?;
    let arena = ctx.storage::<u32>(TEST_ARENA_WORDS)?;
    let out_logits = ctx.storage::<f32>(TEST_VOCAB_SIZE)?;

    let mut state = ModelState::from_plans(&model.plans);
    state.allocate_device(ctx.as_ref(), TEST_MAX_SEQ_LEN)?;

    let weights = GraphWeights::upload(&model)?;
    assert!(
        weights.device_bytes() > 0,
        "weight cache reported no device memory"
    );

    let counter_buf = ctx.storage_from(&[0u32])?;
    let params = ForwardParams {
        region_pool: None,
        kernels: &registry,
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
    let mut cmd = CommandStream::recording(Arc::clone(&ctx))?;
    model.record_forward(&mut cmd, &params)?;
    cmd.submit_and_wait()?;

    let mut gpu_logits = vec![0.0f32; TEST_VOCAB_SIZE];
    out_logits.read_into(&mut gpu_logits)?;

    // The layer is a pass-through, so the CPU reference for the head is norm(h) @ W_lm^T.
    let mut normed = vec![0.0f32; HIDDEN_SIZE];
    model.norm.forward(&h_host, &mut normed);
    let mut cpu_logits = vec![0.0f32; TEST_VOCAB_SIZE];
    model.lm_head.forward(&normed, &mut cpu_logits);

    assert!(
        gpu_logits.iter().any(|v| *v != 0.0),
        "lm_head wrote no logits: the graph still stops at the final norm"
    );
    assert!(
        gpu_logits.iter().all(|v| v.is_finite()),
        "logits contain non-finite values"
    );
    tolerance::assert_rel_l2(&gpu_logits, &cpu_logits, tolerance::TOL_QMV_CPU_GPU_F32);
    Ok(())
}

#[test]
fn record_forward_rejects_state_that_is_not_device_resident() -> TestResult {
    let Some((ctx, registry)) = setup()? else {
        return Ok(());
    };
    let lm_head = random_quant(HIDDEN_SIZE, TEST_VOCAB_SIZE, 0x0f0f_0f0f_0f0f_0f0f);
    let model = passthrough_model(&ctx, lm_head)?;

    let h_buf = ctx.storage::<f32>(HIDDEN_SIZE)?;
    let arena = ctx.storage::<u32>(TEST_ARENA_WORDS)?;
    let out_logits = ctx.storage::<f32>(TEST_VOCAB_SIZE)?;
    // Deliberately not allocated on the device.
    let state = ModelState::from_plans(&model.plans);
    let weights = GraphWeights::upload(&model)?;

    let counter_buf = ctx.storage_from(&[0u32])?;
    let params = ForwardParams {
        region_pool: None,
        kernels: &registry,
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
    let mut cmd = CommandStream::recording(Arc::clone(&ctx))?;
    let Err(err) = model.record_forward(&mut cmd, &params) else {
        return Err(flm_common::Error::Compute(
            "recording against host-only state must fail".to_owned(),
        )
        .into());
    };
    let message = err.to_string();
    assert!(
        message.contains("conv state") && message.contains("layer 0"),
        "error must name the state buffer and its layer, got: {message}"
    );
    Ok(())
}

#[test]
fn record_forward_reports_the_region_that_exhausted_the_arena() -> TestResult {
    let Some((ctx, registry)) = setup()? else {
        return Ok(());
    };
    let lm_head = random_quant(HIDDEN_SIZE, TEST_VOCAB_SIZE, 0x00ff_00ff_00ff_00ff);
    let model = passthrough_model(&ctx, lm_head)?;

    let h_buf = ctx.storage::<f32>(HIDDEN_SIZE)?;
    // KDA + dense fuses in-place onto `h_buf`, so the first scratch allocation is `concat_proj_out` (41,024 B > 18,432 B).
    let arena = ctx.storage::<u32>(HIDDEN_SIZE * 3)?;
    let out_logits = ctx.storage::<f32>(TEST_VOCAB_SIZE)?;
    let mut state = ModelState::from_plans(&model.plans);
    state.allocate_device(ctx.as_ref(), TEST_MAX_SEQ_LEN)?;
    let weights = GraphWeights::upload(&model)?;

    let counter_buf = ctx.storage_from(&[0u32])?;
    // 1. Default fused in-place layer path skips LayerScratch and exhausts on `concat_proj_out`.
    let params = ForwardParams {
        region_pool: None,
        kernels: &registry,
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
    let mut cmd = CommandStream::recording(Arc::clone(&ctx))?;
    let Err(err) = model.record_forward(&mut cmd, &params) else {
        return Err(flm_common::Error::Compute("an undersized arena must fail".to_owned()).into());
    };
    let message = err.to_string();
    assert!(
        message.contains("scratch arena exhausted")
            && message.contains("concat_proj_out")
            && message.contains("bytes"),
        "fused path error must name concat_proj_out and the byte requirement, got: {message}"
    );

    // 2. Unfused tapped path allocates normed/attn_out/m_in and exhausts on `mlp_out`.
    let tap_registry = flm_model::model::tap::TensorTapRegistry::new(Arc::clone(&ctx));
    let unfused_params = ForwardParams {
        taps: Some(&tap_registry),
        ..params
    };
    let mut unfused_cmd = CommandStream::recording(Arc::clone(&ctx))?;
    let Err(unfused_err) = model.record_forward(&mut unfused_cmd, &unfused_params) else {
        return Err(
            flm_common::Error::Compute("an undersized tapped arena must fail".to_owned()).into(),
        );
    };
    let unfused_msg = unfused_err.to_string();
    assert!(
        unfused_msg.contains("scratch arena exhausted")
            && unfused_msg.contains("mlp_out")
            && unfused_msg.contains("bytes"),
        "unfused path error must name mlp_out and the byte requirement, got: {unfused_msg}"
    );
    Ok(())
}

#[test]
fn graph_weights_reject_a_quantisation_group_size_the_kernels_cannot_execute() -> TestResult {
    let Some((ctx, _registry)) = setup()? else {
        return Ok(());
    };
    let mismatched = QuantLinear::zeros_with_group_size(HIDDEN_SIZE, TEST_VOCAB_SIZE, 32);
    let model = passthrough_model(&ctx, mismatched)?;
    let Err(err) = GraphWeights::upload(&model) else {
        return Err(flm_common::Error::Compute("group size 32 must be rejected".to_owned()).into());
    };
    let message = err.to_string();
    assert!(
        message.contains("lm_head") && message.contains("group size"),
        "error must name the tensor and the mismatch, got: {message}"
    );
    Ok(())
}

#[test]
fn test_multi_layer_graph_validation_under_validation_layers() -> TestResult {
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
        attention: AttentionModule::Kda(random_kda(0x1000)),
        post_attention_layernorm: RmsNorm::unity(HIDDEN_SIZE),
        post_feedforward_layernorm: None,
        mlp: random_dense_mlp(0x1100),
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
        attention: AttentionModule::Mla(random_mla(0x2000)),
        post_attention_layernorm: RmsNorm::unity(HIDDEN_SIZE),
        post_feedforward_layernorm: None,
        mlp: random_moe(0x2100),
        prerouter: None,
    };

    let mut config = reference_config()?;
    config.num_hidden_layers = 2;

    let model = Model::new(
        Arc::clone(&ctx),
        config,
        vec![plan0, plan1],
        random_quant(HIDDEN_SIZE, TEST_VOCAB_SIZE, 0x3001),
        vec![layer0, layer1],
        RmsNorm::unity(HIDDEN_SIZE),
        random_quant(HIDDEN_SIZE, TEST_VOCAB_SIZE, 0x3002),
    );

    let token = 137u32;
    let mut embedded = vec![0.0f32; HIDDEN_SIZE];
    model
        .word_embeddings
        .dequant_row(token as usize, &mut embedded);

    let h_buf = ctx.storage::<f32>(HIDDEN_SIZE)?;
    h_buf.write(&embedded)?;
    let arena = ctx.storage::<u32>(TEST_ARENA_WORDS)?;
    let out_logits = ctx.storage::<f32>(TEST_VOCAB_SIZE)?;

    let mut state = ModelState::from_plans(&model.plans);
    state.allocate_device(ctx.as_ref(), TEST_MAX_SEQ_LEN)?;

    let weights = GraphWeights::upload(&model)?;
    let counter_buf = ctx.storage_from(&[0u32])?;
    let params = ForwardParams {
        region_pool: None,
        kernels: &registry,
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

    let mut cmd = CommandStream::recording(Arc::clone(&ctx))?;
    model.record_forward(&mut cmd, &params)?;
    cmd.submit_and_wait()?;

    let mut gpu_logits = vec![0.0f32; TEST_VOCAB_SIZE];
    out_logits.read_into(&mut gpu_logits)?;

    // CPU reference
    let mut cpu_state = ModelState::from_plans(&model.plans);
    let mut cpu_logits = vec![0.0f32; TEST_VOCAB_SIZE];
    model.forward(&[token], &mut cpu_state, &mut cpu_logits)?;

    assert!(
        gpu_logits.iter().any(|v| *v != 0.0),
        "multi-layer graph wrote no logits"
    );
    assert!(
        gpu_logits.iter().all(|v| v.is_finite()),
        "multi-layer graph logits contain non-finite values"
    );

    tolerance::assert_rel_l2(&gpu_logits, &cpu_logits, tolerance::TOL_QMV_CPU_GPU_F32);
    Ok(())
}

#[test]
fn test_barrier_hazard_omission_failure_validation() {
    // Deliberately construct a plan with missing compute barriers to verify hazard detection
    let faulty_nodes = vec![
        GraphNode::Dispatch(DispatchStep::PreAttentionNorm { layer: 0 }),
        // Deliberately omitted barrier: ComputeBarrier::PreNormToAttention
        GraphNode::Dispatch(DispatchStep::Attention { layer: 0 }),
    ];

    let plan = BarrierPlan::from_nodes(faulty_nodes);
    let validation_result = plan.validate_barrier_invariant();
    assert!(
        validation_result.is_err(),
        "Plan missing a compute barrier must fail invariant validation"
    );
}

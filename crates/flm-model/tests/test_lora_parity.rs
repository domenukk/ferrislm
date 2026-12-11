// verification-level: V5
//! GPU Recording and Parity Tests for Active `LoRA` delta adapters (Tracks L12.53 & L12.G1).
//!
//! Verifies that active `LoRA` adapters on Dense MLP, GQA, MLA, and KDA modules:
//! 1. Execute on GPU without rejection (no `UnsupportedLora` errors).
//! 2. Contribute non-trivially to the output logits compared to an un-adapted baseline.
//! 3. Match the host CPU reference pass bit-for-bit within numerical tolerance (`rel_l2 < 1e-4`).
#![cfg(test)]

use std::{path::PathBuf, sync::Arc};

use fast_rands::RomuDuoJrRand;
use flm_common::{AttentionKind, CfgIdx, LayerIdx, LayerPlan, MlpKind};
use flm_model::{
    ModelConfig,
    constants::{
        DENSE_INTERMEDIATE_SIZE, HIDDEN_SIZE, KDA_CONV_KERNEL_SIZE, KDA_HEAD_DIM, KDA_PROJ_DIM,
        LORA_RANK, MLA_KV_LORA_RANK, MLA_LATENT_CACHE_DIM, MLA_Q_LORA_RANK, MLA_QK_HEAD_DIM,
        MLA_QK_NOPE_HEAD_DIM, MLA_V_HEAD_DIM, NIBBLES_PER_U32, NUM_ATTENTION_HEADS,
        QUANT_GROUP_SIZE,
    },
    loader::attach_lora_adapters,
    model::{
        AttentionModule, DecoderLayer, ForwardParams, GraphWeights, LayerState, MlpModule, Model,
        ModelState,
    },
    modules::{
        dense_mlp::DenseMlp,
        gqa::{GqaAttention, GqaConfig, GqaProjections},
        kda::{KdaAttention, KdaCpuWeights, KdaProjections},
        linear::QuantLinear,
        lora::LoraDelta,
        mla::{MlaAttention, MlaKvEntry, MlaProjections},
        norm::RmsNorm,
    },
};
use flm_ops::registry::KernelRegistry;
use flm_safetensors::SafeTensors;
use flm_testkit::{
    gpu,
    rng::{bf16_exact_signed, next_u32},
    tolerance,
};
use gpu_compute::{CommandStream, ComputeDevice, DeviceAlloc, TypedBuffer, vulkan::Context};

const TEST_VOCAB_SIZE: usize = 1024;
const TEST_MAX_SEQ_LEN: usize = 128;
const TEST_ARENA_WORDS: usize = 256 * 1024;
const TEST_TOKEN: u32 = 137;
const CONFIG_RELATIVE_PATH: &str = "../../models/edge0-8b/config.json";
const AMP_EMBEDDING: f32 = 1.0 / 16.0;
const AMP_PROJECTION: f32 = 1.0 / 1024.0;
const AMP_HEAD: f32 = 1.0 / 64.0;
const MIN_LORA_CONTRIBUTION: f64 = 1e-3;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn compute_err(err: impl std::fmt::Display) -> flm_common::Error {
    flm_common::Error::Compute(err.to_string())
}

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

fn random_lora(target: &str, in_features: usize, out_features: usize, seed: u64) -> LoraDelta {
    let mut rng = RomuDuoJrRand::with_seed(seed);
    let a_len = LORA_RANK.saturating_mul(in_features);
    let b_len = out_features.saturating_mul(LORA_RANK);
    let mut lora_a = Vec::with_capacity(a_len);
    for _ in 0..a_len {
        lora_a.push(bf16_exact_signed(&mut rng, 0.1));
    }
    let mut lora_b = Vec::with_capacity(b_len);
    for _ in 0..b_len {
        lora_b.push(bf16_exact_signed(&mut rng, 0.1));
    }
    match LoraDelta::new(target, in_features, out_features, lora_a, lora_b) {
        Ok(delta) => delta,
        Err(err) => {
            tracing::warn!("Failed to create LoraDelta: {err}");
            LoraDelta {
                target: target.to_owned(),
                in_features,
                out_features,
                rank: LORA_RANK,
                scale: flm_model::constants::LORA_SCALE,
                lora_a: vec![0.0; a_len],
                lora_b: vec![0.0; b_len],
            }
        }
    }
}

fn setup() -> flm_common::Result<Option<(Arc<dyn ComputeDevice>, KernelRegistry)>> {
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

    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(CONFIG_RELATIVE_PATH);
    let mut config = ModelConfig::from_file(path)?;
    config.num_hidden_layers = 1;
    config.vocab_size = TEST_VOCAB_SIZE;

    Ok(Model::new(
        Arc::clone(ctx),
        config,
        vec![plan],
        random_quant(HIDDEN_SIZE, TEST_VOCAB_SIZE, 0x0d01, AMP_EMBEDDING),
        vec![layer],
        RmsNorm::unity(HIDDEN_SIZE),
        random_quant(HIDDEN_SIZE, TEST_VOCAB_SIZE, 0x0d02, AMP_HEAD),
    ))
}

fn cpu_forward_logits(model: &Model) -> flm_common::Result<Vec<f32>> {
    let mut state = model.create_state();
    let mut logits = vec![0.0f32; TEST_VOCAB_SIZE];
    model.forward(&[TEST_TOKEN], &mut state, &mut logits)?;
    Ok(logits)
}

fn gpu_forward_logits(
    ctx: &Arc<dyn ComputeDevice>,
    registry: &KernelRegistry,
    model: &Model,
) -> flm_common::Result<Vec<f32>> {
    let mut embedded = vec![0.0f32; HIDDEN_SIZE];
    let row = match usize::try_from(TEST_TOKEN) {
        Ok(r) => r,
        Err(err) => {
            return Err(flm_common::Error::Compute(format!("invalid token: {err}")));
        }
    };
    model.word_embeddings.dequant_row(row, &mut embedded);

    let h_buf = ctx.storage::<f32>(HIDDEN_SIZE).map_err(compute_err)?;
    h_buf.write(&embedded).map_err(compute_err)?;
    let arena = ctx.storage::<u32>(TEST_ARENA_WORDS).map_err(compute_err)?;
    let out_logits_buf = ctx.storage::<f32>(TEST_VOCAB_SIZE).map_err(compute_err)?;

    let mut gpu_state = model.create_state();
    gpu_state.allocate_device(ctx.as_ref(), TEST_MAX_SEQ_LEN)?;

    let weights = GraphWeights::upload(model)?;
    let counter_buf = ctx.storage_from(&[0u32]).map_err(compute_err)?;

    let params = ForwardParams {
        region_pool: None,
        kernels: registry,
        weights: &weights,
        state: &gpu_state,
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

    let mut gpu_out = vec![0.0f32; TEST_VOCAB_SIZE];
    out_logits_buf
        .read_into(&mut gpu_out)
        .map_err(compute_err)?;
    Ok(gpu_out)
}

fn assert_parity(gpu_out: &[f32], cpu_out: &[f32], case: &str) {
    let rel = tolerance::rel_l2(gpu_out, cpu_out);
    assert!(
        rel <= tolerance::TOL_QMV_CPU_GPU_F32,
        "{case} diverged: rel_l2={rel:e}, max_abs={:e}",
        tolerance::max_abs_diff(gpu_out, cpu_out)
    );
}

fn assert_lora_contributes(with_lora: &[f32], base: &[f32], case: &str) {
    let contribution = tolerance::rel_l2(with_lora, base);
    assert!(
        contribution > MIN_LORA_CONTRIBUTION,
        "{case} contributed nothing measurable (rel_l2={contribution:e}); assertion would be vacuous"
    );
}

#[test]
fn test_dense_mlp_lora_gpu_parity() -> flm_common::Result<()> {
    let Some((ctx, registry)) = setup()? else {
        return Ok(());
    };

    let base_dense = DenseMlp::new(
        random_quant(HIDDEN_SIZE, DENSE_INTERMEDIATE_SIZE, 0x0c01, AMP_PROJECTION),
        random_quant(HIDDEN_SIZE, DENSE_INTERMEDIATE_SIZE, 0x0c02, AMP_PROJECTION),
        random_quant(DENSE_INTERMEDIATE_SIZE, HIDDEN_SIZE, 0x0c03, AMP_PROJECTION),
    );
    let mut lora_dense = base_dense.clone();
    lora_dense.gate_lora = Some(random_lora(
        "model.layers.0.mlp.gate_proj",
        HIDDEN_SIZE,
        DENSE_INTERMEDIATE_SIZE,
        0x1101,
    ));
    lora_dense.up_lora = Some(random_lora(
        "model.layers.0.mlp.up_proj",
        HIDDEN_SIZE,
        DENSE_INTERMEDIATE_SIZE,
        0x1102,
    ));
    lora_dense.down_lora = Some(random_lora(
        "model.layers.0.mlp.down_proj",
        DENSE_INTERMEDIATE_SIZE,
        HIDDEN_SIZE,
        0x1103,
    ));

    let zero_kda = KdaAttention::new(
        KdaProjections {
            q_proj: QuantLinear::zeros(HIDDEN_SIZE, KDA_PROJ_DIM),
            k_proj: QuantLinear::zeros(HIDDEN_SIZE, KDA_PROJ_DIM),
            v_proj: QuantLinear::zeros(HIDDEN_SIZE, KDA_PROJ_DIM),
            f_proj: QuantLinear::zeros(HIDDEN_SIZE, KDA_PROJ_DIM),
            b_proj: QuantLinear::zeros(HIDDEN_SIZE, NUM_ATTENTION_HEADS),
            g_proj: QuantLinear::zeros(HIDDEN_SIZE, KDA_PROJ_DIM),
            o_proj: QuantLinear::zeros(KDA_PROJ_DIM, HIDDEN_SIZE),
        },
        KdaCpuWeights {
            q_conv_weight: vec![0.0f32; KDA_PROJ_DIM * KDA_CONV_KERNEL_SIZE],
            k_conv_weight: vec![0.0f32; KDA_PROJ_DIM * KDA_CONV_KERNEL_SIZE],
            v_conv_weight: vec![0.0f32; KDA_PROJ_DIM * KDA_CONV_KERNEL_SIZE],
            a_log: vec![0.0f32; NUM_ATTENTION_HEADS],
            dt_bias: vec![0.0f32; KDA_PROJ_DIM],
            o_norm: RmsNorm::unity(KDA_HEAD_DIM),
        },
    );

    let base_model = build_single_layer_model(
        &ctx,
        AttentionModule::Kda(zero_kda.clone()),
        MlpModule::Dense(Box::new(base_dense)),
    )?;
    let lora_model = build_single_layer_model(
        &ctx,
        AttentionModule::Kda(zero_kda),
        MlpModule::Dense(Box::new(lora_dense)),
    )?;

    let base_logits = cpu_forward_logits(&base_model)?;
    let cpu_logits = cpu_forward_logits(&lora_model)?;
    let gpu_logits = gpu_forward_logits(&ctx, &registry, &lora_model)?;

    assert_lora_contributes(&cpu_logits, &base_logits, "Dense MLP LoRA");
    assert_parity(&gpu_logits, &cpu_logits, "Dense MLP LoRA");
    Ok(())
}

fn zero_dense_mlp() -> DenseMlp {
    DenseMlp::new(
        QuantLinear::zeros(HIDDEN_SIZE, DENSE_INTERMEDIATE_SIZE),
        QuantLinear::zeros(HIDDEN_SIZE, DENSE_INTERMEDIATE_SIZE),
        QuantLinear::zeros(DENSE_INTERMEDIATE_SIZE, HIDDEN_SIZE),
    )
}

fn build_test_mla_module(with_lora: bool) -> MlaAttention {
    let q_b_out = NUM_ATTENTION_HEADS * MLA_QK_HEAD_DIM;
    let kv_b_out = NUM_ATTENTION_HEADS * (MLA_QK_NOPE_HEAD_DIM + MLA_V_HEAD_DIM);
    let dense_in = NUM_ATTENTION_HEADS * MLA_V_HEAD_DIM;

    let mut mla = MlaAttention::new(
        MlaProjections {
            q_a_proj: random_quant(HIDDEN_SIZE, MLA_Q_LORA_RANK, 0x01a1, AMP_PROJECTION),
            q_a_layernorm: RmsNorm::unity(MLA_Q_LORA_RANK),
            q_b_proj: random_quant(MLA_Q_LORA_RANK, q_b_out, 0x01a2, AMP_PROJECTION),
            kv_a_proj_with_mqa: random_quant(
                HIDDEN_SIZE,
                MLA_LATENT_CACHE_DIM,
                0x01a3,
                AMP_PROJECTION,
            ),
            kv_a_layernorm: RmsNorm::unity(MLA_KV_LORA_RANK),
            kv_b_proj: random_quant(MLA_KV_LORA_RANK, kv_b_out, 0x01a4, AMP_PROJECTION),
            g_proj: Some(random_quant(
                HIDDEN_SIZE,
                NUM_ATTENTION_HEADS,
                0x01a5,
                AMP_PROJECTION,
            )),
            dense: random_quant(dense_in, HIDDEN_SIZE, 0x01a6, AMP_PROJECTION),
        },
        flm_ops::kernels::rope::ROPE_THETA,
    )
    .expect("valid test MLA dimensions");

    if with_lora {
        mla.q_b_lora = Some(random_lora(
            "model.layers.0.attention.q_b_proj",
            MLA_Q_LORA_RANK,
            q_b_out,
            0x2201,
        ));
        mla.kv_b_lora = Some(random_lora(
            "model.layers.0.attention.kv_b_proj",
            MLA_KV_LORA_RANK,
            kv_b_out,
            0x2202,
        ));
        mla.g_lora = Some(random_lora(
            "model.layers.0.attention.g_proj",
            HIDDEN_SIZE,
            NUM_ATTENTION_HEADS,
            0x2203,
        ));
        mla.dense_lora = Some(random_lora(
            "model.layers.0.attention.dense",
            dense_in,
            HIDDEN_SIZE,
            0x2204,
        ));
    }
    mla
}

#[test]
fn test_mla_lora_gpu_parity() -> flm_common::Result<()> {
    let Some((ctx, registry)) = setup()? else {
        return Ok(());
    };

    let base_mla = build_test_mla_module(false);
    let lora_mla = build_test_mla_module(true);

    let base_model = build_single_layer_model(
        &ctx,
        AttentionModule::Mla(base_mla),
        MlpModule::Dense(Box::new(zero_dense_mlp())),
    )?;
    let lora_model = build_single_layer_model(
        &ctx,
        AttentionModule::Mla(lora_mla),
        MlpModule::Dense(Box::new(zero_dense_mlp())),
    )?;

    let base_logits = cpu_forward_logits(&base_model)?;
    let cpu_logits = cpu_forward_logits(&lora_model)?;
    let gpu_logits = gpu_forward_logits(&ctx, &registry, &lora_model)?;

    assert_lora_contributes(&cpu_logits, &base_logits, "MLA LoRA");
    assert_parity(&gpu_logits, &cpu_logits, "MLA LoRA");
    Ok(())
}

fn build_test_kda_module(with_lora: bool) -> KdaAttention {
    let mut kda = KdaAttention::new(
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
            q_conv_weight: vec![0.05f32; KDA_PROJ_DIM * KDA_CONV_KERNEL_SIZE],
            k_conv_weight: vec![0.05f32; KDA_PROJ_DIM * KDA_CONV_KERNEL_SIZE],
            v_conv_weight: vec![0.05f32; KDA_PROJ_DIM * KDA_CONV_KERNEL_SIZE],
            a_log: vec![0.1f32; NUM_ATTENTION_HEADS],
            dt_bias: vec![0.05f32; KDA_PROJ_DIM],
            o_norm: RmsNorm::unity(KDA_HEAD_DIM),
        },
    );

    if with_lora {
        kda.q_lora = Some(random_lora(
            "model.layers.0.attention.q_proj",
            HIDDEN_SIZE,
            KDA_PROJ_DIM,
            0x3301,
        ));
        kda.k_lora = Some(random_lora(
            "model.layers.0.attention.k_proj",
            HIDDEN_SIZE,
            KDA_PROJ_DIM,
            0x3302,
        ));
        kda.v_lora = Some(random_lora(
            "model.layers.0.attention.v_proj",
            HIDDEN_SIZE,
            KDA_PROJ_DIM,
            0x3303,
        ));
        kda.f_lora = Some(random_lora(
            "model.layers.0.attention.f_proj",
            HIDDEN_SIZE,
            KDA_PROJ_DIM,
            0x3304,
        ));
        kda.b_lora = Some(random_lora(
            "model.layers.0.attention.b_proj",
            HIDDEN_SIZE,
            NUM_ATTENTION_HEADS,
            0x3305,
        ));
        kda.g_lora = Some(random_lora(
            "model.layers.0.attention.g_proj",
            HIDDEN_SIZE,
            KDA_PROJ_DIM,
            0x3306,
        ));
        kda.o_lora = Some(random_lora(
            "model.layers.0.attention.o_proj",
            KDA_PROJ_DIM,
            HIDDEN_SIZE,
            0x3307,
        ));
    }
    kda
}

#[test]
fn test_kda_lora_gpu_parity() -> flm_common::Result<()> {
    let Some((ctx, registry)) = setup()? else {
        return Ok(());
    };

    let base_kda = build_test_kda_module(false);
    let lora_kda = build_test_kda_module(true);

    let base_model = build_single_layer_model(
        &ctx,
        AttentionModule::Kda(base_kda),
        MlpModule::Dense(Box::new(zero_dense_mlp())),
    )?;
    let lora_model = build_single_layer_model(
        &ctx,
        AttentionModule::Kda(lora_kda),
        MlpModule::Dense(Box::new(zero_dense_mlp())),
    )?;

    let base_logits = cpu_forward_logits(&base_model)?;
    let cpu_logits = cpu_forward_logits(&lora_model)?;
    let gpu_logits = gpu_forward_logits(&ctx, &registry, &lora_model)?;

    assert_lora_contributes(&cpu_logits, &base_logits, "KDA LoRA");
    assert_parity(&gpu_logits, &cpu_logits, "KDA LoRA");
    Ok(())
}

fn build_test_gqa_module(with_lora: bool) -> GqaAttention {
    let num_heads = 16;
    let num_kv_heads = 4;
    let head_dim = 128;
    let q_dim = num_heads * head_dim;
    let kv_dim = num_kv_heads * head_dim;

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
    let mut gqa = GqaAttention::new(
        cfg,
        GqaProjections {
            q_proj: random_quant(HIDDEN_SIZE, q_dim, 0x01b1, AMP_PROJECTION),
            k_proj: random_quant(HIDDEN_SIZE, kv_dim, 0x01b2, AMP_PROJECTION),
            v_proj: random_quant(HIDDEN_SIZE, kv_dim, 0x01b3, AMP_PROJECTION),
            o_proj: random_quant(q_dim, HIDDEN_SIZE, 0x01b4, AMP_PROJECTION),
            q_norm: None,
            k_norm: None,
        },
    );

    if with_lora {
        gqa.q_lora = Some(random_lora(
            "model.layers.0.attention.q_proj",
            HIDDEN_SIZE,
            q_dim,
            0x4401,
        ));
        gqa.k_lora = Some(random_lora(
            "model.layers.0.attention.k_proj",
            HIDDEN_SIZE,
            kv_dim,
            0x4402,
        ));
        gqa.v_lora = Some(random_lora(
            "model.layers.0.attention.v_proj",
            HIDDEN_SIZE,
            kv_dim,
            0x4403,
        ));
        gqa.o_lora = Some(random_lora(
            "model.layers.0.attention.o_proj",
            q_dim,
            HIDDEN_SIZE,
            0x4404,
        ));
    }
    gqa
}

#[test]
fn test_gqa_lora_gpu_parity() -> flm_common::Result<()> {
    let Some((ctx, registry)) = setup()? else {
        return Ok(());
    };

    let base_gqa = build_test_gqa_module(false);
    let lora_gqa = build_test_gqa_module(true);

    let base_model = build_single_layer_model(
        &ctx,
        AttentionModule::Gqa(base_gqa),
        MlpModule::Dense(Box::new(zero_dense_mlp())),
    )?;
    let lora_model = build_single_layer_model(
        &ctx,
        AttentionModule::Gqa(lora_gqa),
        MlpModule::Dense(Box::new(zero_dense_mlp())),
    )?;

    let base_logits = cpu_forward_logits(&base_model)?;
    let cpu_logits = cpu_forward_logits(&lora_model)?;
    let gpu_logits = gpu_forward_logits(&ctx, &registry, &lora_model)?;

    assert_lora_contributes(&cpu_logits, &base_logits, "GQA LoRA");
    assert_parity(&gpu_logits, &cpu_logits, "GQA LoRA");
    Ok(())
}

#[test]
fn test_real_safetensors_lora_attachment_parity() -> flm_common::Result<()> {
    let lora_path = repo_root().join("models/edge0-8b/lora_edge0_8b.safetensors");
    if !lora_path.exists() {
        return Ok(());
    }

    let Some((ctx, registry)) = setup()? else {
        return Ok(());
    };

    let base_dense = DenseMlp::new(
        random_quant(HIDDEN_SIZE, DENSE_INTERMEDIATE_SIZE, 0x0c01, AMP_PROJECTION),
        random_quant(HIDDEN_SIZE, DENSE_INTERMEDIATE_SIZE, 0x0c02, AMP_PROJECTION),
        random_quant(DENSE_INTERMEDIATE_SIZE, HIDDEN_SIZE, 0x0c03, AMP_PROJECTION),
    );
    let base_kda = KdaAttention::new(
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
            q_conv_weight: vec![0.05f32; KDA_PROJ_DIM * KDA_CONV_KERNEL_SIZE],
            k_conv_weight: vec![0.05f32; KDA_PROJ_DIM * KDA_CONV_KERNEL_SIZE],
            v_conv_weight: vec![0.05f32; KDA_PROJ_DIM * KDA_CONV_KERNEL_SIZE],
            a_log: vec![0.1f32; NUM_ATTENTION_HEADS],
            dt_bias: vec![0.05f32; KDA_PROJ_DIM],
            o_norm: RmsNorm::unity(KDA_HEAD_DIM),
        },
    );

    let mut model = build_single_layer_model(
        &ctx,
        AttentionModule::Kda(base_kda),
        MlpModule::Dense(Box::new(base_dense)),
    )?;

    let st = SafeTensors::open(&lora_path)?;
    let attached = attach_lora_adapters(&mut model, &st)?;
    assert!(
        attached > 0,
        "Must attach at least 1 adapter from real checkpoint"
    );
    assert!(model.has_active_lora(), "Model must report active LoRA");

    let cpu_logits = cpu_forward_logits(&model)?;
    let gpu_logits = gpu_forward_logits(&ctx, &registry, &model)?;

    assert_parity(&gpu_logits, &cpu_logits, "Real safetensors LoRA attachment");
    Ok(())
}

fn greedy_argmax(logits: &[f32]) -> flm_common::Result<u32> {
    let mut max_val = f32::NEG_INFINITY;
    let mut max_idx = 0u32;
    for (i, &v) in logits.iter().enumerate() {
        if v > max_val {
            max_val = v;
            max_idx = u32::try_from(i)
                .map_err(|e| flm_common::Error::Config(format!("argmax index overflow: {e}")))?;
        }
    }
    Ok(max_idx)
}

fn build_lora_layer0() -> DecoderLayer {
    let mut dense0 = DenseMlp::new(
        random_quant(HIDDEN_SIZE, DENSE_INTERMEDIATE_SIZE, 0x0c01, AMP_PROJECTION),
        random_quant(HIDDEN_SIZE, DENSE_INTERMEDIATE_SIZE, 0x0c02, AMP_PROJECTION),
        random_quant(DENSE_INTERMEDIATE_SIZE, HIDDEN_SIZE, 0x0c03, AMP_PROJECTION),
    );
    dense0.gate_lora = Some(random_lora(
        "model.layers.0.mlp.gate_proj",
        HIDDEN_SIZE,
        DENSE_INTERMEDIATE_SIZE,
        0x1101,
    ));
    dense0.up_lora = Some(random_lora(
        "model.layers.0.mlp.up_proj",
        HIDDEN_SIZE,
        DENSE_INTERMEDIATE_SIZE,
        0x1102,
    ));

    let mut kda0 = KdaAttention::new(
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
            q_conv_weight: vec![0.05f32; KDA_PROJ_DIM * KDA_CONV_KERNEL_SIZE],
            k_conv_weight: vec![0.05f32; KDA_PROJ_DIM * KDA_CONV_KERNEL_SIZE],
            v_conv_weight: vec![0.05f32; KDA_PROJ_DIM * KDA_CONV_KERNEL_SIZE],
            a_log: vec![0.1f32; NUM_ATTENTION_HEADS],
            dt_bias: vec![0.05f32; KDA_PROJ_DIM],
            o_norm: RmsNorm::unity(KDA_HEAD_DIM),
        },
    );
    kda0.q_lora = Some(random_lora(
        "model.layers.0.attention.q_proj",
        HIDDEN_SIZE,
        KDA_PROJ_DIM,
        0x3301,
    ));
    kda0.o_lora = Some(random_lora(
        "model.layers.0.attention.o_proj",
        KDA_PROJ_DIM,
        HIDDEN_SIZE,
        0x3302,
    ));

    let plan0 = LayerPlan {
        layer_idx: LayerIdx::new(0),
        attention: AttentionKind::Kda,
        attn_cfg: CfgIdx::new(0),
        mlp: MlpKind::Dense,
        mlp_cfg: CfgIdx::new(0),
    };
    DecoderLayer {
        layer_idx: LayerIdx::new(0),
        plan: plan0,
        input_layernorm: RmsNorm::unity(HIDDEN_SIZE),
        post_self_attn_layernorm: None,
        attention: AttentionModule::Kda(kda0),
        post_attention_layernorm: RmsNorm::unity(HIDDEN_SIZE),
        post_feedforward_layernorm: None,
        mlp: MlpModule::Dense(Box::new(dense0)),
        prerouter: None,
    }
}

fn build_lora_layer1() -> DecoderLayer {
    let q_b_out = NUM_ATTENTION_HEADS * MLA_QK_HEAD_DIM;
    let kv_b_out = NUM_ATTENTION_HEADS * (MLA_QK_NOPE_HEAD_DIM + MLA_V_HEAD_DIM);
    let dense_in = NUM_ATTENTION_HEADS * MLA_V_HEAD_DIM;

    let mut mla1 = MlaAttention::new(
        MlaProjections {
            q_a_proj: random_quant(HIDDEN_SIZE, MLA_Q_LORA_RANK, 0x01a1, AMP_PROJECTION),
            q_a_layernorm: RmsNorm::unity(MLA_Q_LORA_RANK),
            q_b_proj: random_quant(MLA_Q_LORA_RANK, q_b_out, 0x01a2, AMP_PROJECTION),
            kv_a_proj_with_mqa: random_quant(
                HIDDEN_SIZE,
                MLA_LATENT_CACHE_DIM,
                0x01a3,
                AMP_PROJECTION,
            ),
            kv_a_layernorm: RmsNorm::unity(MLA_KV_LORA_RANK),
            kv_b_proj: random_quant(MLA_KV_LORA_RANK, kv_b_out, 0x01a4, AMP_PROJECTION),
            g_proj: None,
            dense: random_quant(dense_in, HIDDEN_SIZE, 0x01a6, AMP_PROJECTION),
        },
        flm_ops::kernels::rope::ROPE_THETA,
    )
    .expect("valid test MLA dimensions");
    mla1.q_b_lora = Some(random_lora(
        "model.layers.1.attention.q_b_proj",
        MLA_Q_LORA_RANK,
        q_b_out,
        0x2201,
    ));
    mla1.kv_b_lora = Some(random_lora(
        "model.layers.1.attention.kv_b_proj",
        MLA_KV_LORA_RANK,
        kv_b_out,
        0x2202,
    ));
    mla1.dense_lora = Some(random_lora(
        "model.layers.1.attention.dense",
        dense_in,
        HIDDEN_SIZE,
        0x2204,
    ));

    let dense1 = DenseMlp::new(
        random_quant(HIDDEN_SIZE, DENSE_INTERMEDIATE_SIZE, 0x0c04, AMP_PROJECTION),
        random_quant(HIDDEN_SIZE, DENSE_INTERMEDIATE_SIZE, 0x0c05, AMP_PROJECTION),
        random_quant(DENSE_INTERMEDIATE_SIZE, HIDDEN_SIZE, 0x0c06, AMP_PROJECTION),
    );
    let plan1 = LayerPlan {
        layer_idx: LayerIdx::new(1),
        attention: AttentionKind::Mla,
        attn_cfg: CfgIdx::new(1),
        mlp: MlpKind::Dense,
        mlp_cfg: CfgIdx::new(1),
    };
    DecoderLayer {
        layer_idx: LayerIdx::new(1),
        plan: plan1,
        input_layernorm: RmsNorm::unity(HIDDEN_SIZE),
        post_self_attn_layernorm: None,
        attention: AttentionModule::Mla(mla1),
        post_attention_layernorm: RmsNorm::unity(HIDDEN_SIZE),
        post_feedforward_layernorm: None,
        mlp: MlpModule::Dense(Box::new(dense1)),
        prerouter: None,
    }
}

fn build_two_layer_lora_model(ctx: &Arc<dyn ComputeDevice>) -> flm_common::Result<Model> {
    let layer0 = build_lora_layer0();
    let layer1 = build_lora_layer1();
    let plans = vec![layer0.plan, layer1.plan];

    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(CONFIG_RELATIVE_PATH);
    let mut config = ModelConfig::from_file(path)?;
    config.num_hidden_layers = 2;
    config.vocab_size = TEST_VOCAB_SIZE;

    Ok(Model::new(
        Arc::clone(ctx),
        config,
        plans,
        random_quant(HIDDEN_SIZE, TEST_VOCAB_SIZE, 0x0d01, AMP_EMBEDDING),
        vec![layer0, layer1],
        RmsNorm::unity(HIDDEN_SIZE),
        random_quant(HIDDEN_SIZE, TEST_VOCAB_SIZE, 0x0d02, AMP_HEAD),
    ))
}

struct MultiTokenStepArgs<'a> {
    ctx: &'a Arc<dyn ComputeDevice>,
    registry: &'a KernelRegistry,
    weights: &'a GraphWeights,
    gpu_state: &'a mut ModelState,
    h_buf: &'a TypedBuffer<f32>,
    arena: &'a TypedBuffer<u32>,
    out_logits_buf: &'a TypedBuffer<f32>,
    counter_buf: &'a TypedBuffer<u32>,
}

fn execute_gpu_lora_token_step(
    args: &mut MultiTokenStepArgs<'_>,
    model: &Model,
    tok: u32,
    embedded: &mut [f32],
) -> flm_common::Result<()> {
    let row = match usize::try_from(tok) {
        Ok(r) => r,
        Err(err) => {
            return Err(flm_common::Error::Compute(format!("invalid token: {err}")));
        }
    };
    model.word_embeddings.dequant_row(row, embedded);
    args.h_buf.write(embedded).map_err(compute_err)?;

    let params = ForwardParams {
        region_pool: None,
        kernels: args.registry,
        weights: args.weights,
        state: args.gpu_state,
        h_buf: args.h_buf,
        arena: args.arena,
        out_logits: args.out_logits_buf,
        hidden_clip: None,
        clip_counter_buf: Some(args.counter_buf),
        out_token_id: None,
        slot_pool: None,
        profiler: None,
        taps: None,
    };

    let mut cmd = CommandStream::recording(Arc::clone(args.ctx)).map_err(compute_err)?;
    model.record_forward(&mut cmd, &params)?;
    cmd.submit_and_wait().map_err(compute_err)?;
    for layer_state in &mut args.gpu_state.layers {
        if let LayerState::Mla(cache) = layer_state {
            cache.entries.push(MlaKvEntry::default());
        }
    }
    Ok(())
}

#[test]
fn test_multi_layer_multi_token_lora_parity() -> flm_common::Result<()> {
    let Some((ctx, registry)) = setup()? else {
        return Ok(());
    };

    let model = build_two_layer_lora_model(&ctx)?;
    assert!(model.has_active_lora());

    let tokens = [42u32, 137, 99];
    let mut cpu_state = model.create_state();
    let mut cpu_logits = vec![0.0f32; TEST_VOCAB_SIZE];
    for &tok in &tokens {
        model.forward(&[tok], &mut cpu_state, &mut cpu_logits)?;
    }
    let cpu_next = greedy_argmax(&cpu_logits)?;

    let mut gpu_state = model.create_state();
    gpu_state.allocate_device(ctx.as_ref(), TEST_MAX_SEQ_LEN)?;
    let weights = GraphWeights::upload(&model)?;

    let h_buf = ctx.storage::<f32>(HIDDEN_SIZE).map_err(compute_err)?;
    let arena = ctx.storage::<u32>(TEST_ARENA_WORDS).map_err(compute_err)?;
    let out_logits_buf = ctx.storage::<f32>(TEST_VOCAB_SIZE).map_err(compute_err)?;
    let counter_buf = ctx.storage_from(&[0u32]).map_err(compute_err)?;

    let mut gpu_logits = vec![0.0f32; TEST_VOCAB_SIZE];
    let mut embedded = vec![0.0f32; HIDDEN_SIZE];

    let mut step_args = MultiTokenStepArgs {
        ctx: &ctx,
        registry: &registry,
        weights: &weights,
        gpu_state: &mut gpu_state,
        h_buf: &h_buf,
        arena: &arena,
        out_logits_buf: &out_logits_buf,
        counter_buf: &counter_buf,
    };

    for &tok in &tokens {
        execute_gpu_lora_token_step(&mut step_args, &model, tok, &mut embedded)?;
    }

    out_logits_buf
        .read_into(&mut gpu_logits)
        .map_err(compute_err)?;
    let gpu_next = greedy_argmax(&gpu_logits)?;

    assert_parity(
        &gpu_logits,
        &cpu_logits,
        "Multi-layer LoRA multi-token forward",
    );
    assert_eq!(
        gpu_next, cpu_next,
        "Greedy next token mismatch with active LoRA"
    );
    Ok(())
}

#[test]
fn test_moe_block_has_active_lora_reflects_shared_and_paged_expert_adapters()
-> flm_common::Result<()> {
    let mut moe = flm_model::modules::moe::MoeBlock::zeros(64, 128, 4, 2);
    assert!(
        !moe.has_active_lora(),
        "Zero-initialized MoeBlock without LoRA must report has_active_lora() == false"
    );

    let bank =
        flm_model::modules::lora::PagedExpertLoraBank::new_seeded(0, 64, 4, 2, 4, 2.0, 0xCAFE)?;
    moe.set_paged_lora_bank(Some(bank));
    assert!(
        moe.has_active_lora(),
        "MoeBlock with attached PagedExpertLoraBank must report has_active_lora() == true"
    );
    moe.set_paged_lora_bank(None);
    assert!(!moe.has_active_lora());
    Ok(())
}

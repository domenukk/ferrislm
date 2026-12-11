// verification-level: V5
//! Hardware and parity verification for Wave32/Sg16 `qmv_packed_lora` parallel 2-wave `LoRA`
//! projection groups and discrete GPU pure-VRAM reserve + `GTT` spillover.
#![cfg(test)]

use std::{path::PathBuf, sync::Arc};

use fast_rands::RomuDuoJrRand;
use flm_common::{AttentionKind, CfgIdx, LayerIdx, LayerPlan, MlpKind};
use flm_model::{
    ModelConfig,
    constants::{
        DENSE_INTERMEDIATE_SIZE, HIDDEN_SIZE, KDA_CONV_KERNEL_SIZE, KDA_HEAD_DIM, KDA_PROJ_DIM,
        LORA_RANK, NIBBLES_PER_U32, NUM_ATTENTION_HEADS, QUANT_GROUP_SIZE,
    },
    model::{AttentionModule, DecoderLayer, ForwardParams, GraphWeights, MlpModule, Model},
    modules::{
        dense_mlp::DenseMlp,
        kda::{KdaAttention, KdaCpuWeights, KdaProjections},
        linear::QuantLinear,
        lora::LoraDelta,
        norm::RmsNorm,
    },
};
use flm_ops::registry::KernelRegistry;
use flm_testkit::{
    rng::{bf16_exact_signed, next_u32},
    tolerance,
};
use gpu_compute::{
    BindingType, BufferDesc, CommandStream, ComputeDevice, DeviceAlloc, vulkan::Context,
};

const TEST_VOCAB_SIZE: usize = 1024;
const TEST_MAX_SEQ_LEN: usize = 128;
const TEST_ARENA_WORDS: usize = 256 * 1024;
const TEST_TOKEN_STEP0: u32 = 41;
const TEST_TOKEN_STEP1: u32 = 219;
const CONFIG_RELATIVE_PATH: &str = "../../models/edge0-8b/config.json";
const AMP_EMBEDDING: f32 = 1.0 / 16.0;
const AMP_PROJECTION: f32 = 1.0 / 1024.0;
const AMP_HEAD: f32 = 1.0 / 64.0;
const SPILL_TEST_BUFFER_BYTES: u64 = 128 * 1024;
const FORCE_SPILL_RESERVE_BYTES: u64 = u64::MAX >> 1;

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
        lora_a.push(bf16_exact_signed(&mut rng, 0.125));
    }
    let mut lora_b = Vec::with_capacity(b_len);
    for _ in 0..b_len {
        lora_b.push(bf16_exact_signed(&mut rng, 0.125));
    }
    LoraDelta::new(target, in_features, out_features, lora_a, lora_b)
        .expect("seeded test LoraDelta dimensions must be valid")
}

fn build_six_slot_kda_lora_layer() -> DecoderLayer {
    let projs = KdaProjections {
        q_proj: random_quant(HIDDEN_SIZE, KDA_PROJ_DIM, 0x7101, AMP_PROJECTION),
        k_proj: random_quant(HIDDEN_SIZE, KDA_PROJ_DIM, 0x7102, AMP_PROJECTION),
        v_proj: random_quant(HIDDEN_SIZE, KDA_PROJ_DIM, 0x7103, AMP_PROJECTION),
        f_proj: random_quant(HIDDEN_SIZE, KDA_PROJ_DIM, 0x7104, AMP_PROJECTION),
        b_proj: random_quant(HIDDEN_SIZE, NUM_ATTENTION_HEADS, 0x7105, AMP_PROJECTION),
        g_proj: random_quant(HIDDEN_SIZE, KDA_PROJ_DIM, 0x7106, AMP_PROJECTION),
        o_proj: random_quant(KDA_PROJ_DIM, HIDDEN_SIZE, 0x7107, AMP_PROJECTION),
    };
    let cpu_weights = KdaCpuWeights {
        q_conv_weight: vec![0.25f32; KDA_PROJ_DIM * KDA_CONV_KERNEL_SIZE],
        k_conv_weight: vec![-0.15f32; KDA_PROJ_DIM * KDA_CONV_KERNEL_SIZE],
        v_conv_weight: vec![0.20f32; KDA_PROJ_DIM * KDA_CONV_KERNEL_SIZE],
        a_log: vec![-0.5f32; NUM_ATTENTION_HEADS],
        dt_bias: vec![0.1f32; KDA_PROJ_DIM],
        o_norm: RmsNorm::unity(KDA_HEAD_DIM),
    };
    let mut kda = KdaAttention::new(projs, cpu_weights);
    kda.q_lora = Some(random_lora("q_proj", HIDDEN_SIZE, KDA_PROJ_DIM, 0x8101));
    kda.k_lora = Some(random_lora("k_proj", HIDDEN_SIZE, KDA_PROJ_DIM, 0x8102));
    kda.v_lora = Some(random_lora("v_proj", HIDDEN_SIZE, KDA_PROJ_DIM, 0x8103));
    kda.f_lora = Some(random_lora("f_proj", HIDDEN_SIZE, KDA_PROJ_DIM, 0x8104));
    kda.b_lora = Some(random_lora(
        "b_proj",
        HIDDEN_SIZE,
        NUM_ATTENTION_HEADS,
        0x8105,
    ));
    kda.g_lora = Some(random_lora("g_proj", HIDDEN_SIZE, KDA_PROJ_DIM, 0x8106));
    kda.o_lora = Some(random_lora("o_proj", KDA_PROJ_DIM, HIDDEN_SIZE, 0x8107));

    let mut dense = DenseMlp::new(
        random_quant(HIDDEN_SIZE, DENSE_INTERMEDIATE_SIZE, 0x7201, AMP_PROJECTION),
        random_quant(HIDDEN_SIZE, DENSE_INTERMEDIATE_SIZE, 0x7202, AMP_PROJECTION),
        random_quant(DENSE_INTERMEDIATE_SIZE, HIDDEN_SIZE, 0x7203, AMP_PROJECTION),
    );
    dense.gate_lora = Some(random_lora(
        "gate_proj",
        HIDDEN_SIZE,
        DENSE_INTERMEDIATE_SIZE,
        0x8201,
    ));
    dense.up_lora = Some(random_lora(
        "up_proj",
        HIDDEN_SIZE,
        DENSE_INTERMEDIATE_SIZE,
        0x8202,
    ));
    dense.down_lora = Some(random_lora(
        "down_proj",
        DENSE_INTERMEDIATE_SIZE,
        HIDDEN_SIZE,
        0x8203,
    ));

    let plan = LayerPlan {
        layer_idx: LayerIdx::new(0),
        attention: AttentionKind::Kda,
        attn_cfg: CfgIdx::new(0),
        mlp: MlpKind::Dense,
        mlp_cfg: CfgIdx::new(0),
    };
    DecoderLayer {
        layer_idx: LayerIdx::new(0),
        plan,
        input_layernorm: RmsNorm::unity(HIDDEN_SIZE),
        post_self_attn_layernorm: None,
        attention: AttentionModule::Kda(kda),
        post_attention_layernorm: RmsNorm::unity(HIDDEN_SIZE),
        post_feedforward_layernorm: None,
        mlp: MlpModule::Dense(Box::new(dense)),
        prerouter: None,
    }
}

#[test]
fn test_parallel_six_slot_qmv_packed_lora_matches_cpu_reference() -> flm_common::Result<()> {
    let ctx: Arc<dyn ComputeDevice> =
        Arc::new(Context::new().expect("Vulkan Context::new must succeed"));
    let registry = KernelRegistry::new(Arc::clone(&ctx)).map_err(compute_err)?;

    let cfg_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(CONFIG_RELATIVE_PATH);
    let mut config = ModelConfig::from_file(cfg_path)?;
    config.num_hidden_layers = 1;
    config.vocab_size = TEST_VOCAB_SIZE;

    let layer = build_six_slot_kda_lora_layer();
    let plan = layer.plan;

    let model = Model::new(
        Arc::clone(&ctx),
        config,
        vec![plan],
        random_quant(HIDDEN_SIZE, TEST_VOCAB_SIZE, 0x9001, AMP_EMBEDDING),
        vec![layer],
        RmsNorm::unity(HIDDEN_SIZE),
        random_quant(HIDDEN_SIZE, TEST_VOCAB_SIZE, 0x9002, AMP_HEAD),
    );

    let weights = GraphWeights::upload(&model)?;
    let mut gpu_state = model.create_state();
    gpu_state.allocate_device(ctx.as_ref(), TEST_MAX_SEQ_LEN)?;
    let mut cpu_state = model.create_state();

    let h_buf = ctx.storage::<f32>(HIDDEN_SIZE).map_err(compute_err)?;
    let arena = ctx.storage::<u32>(TEST_ARENA_WORDS).map_err(compute_err)?;
    let out_logits_buf = ctx.storage::<f32>(TEST_VOCAB_SIZE).map_err(compute_err)?;
    let counter_buf = ctx.storage_from(&[0u32]).map_err(compute_err)?;

    let mut embedded = vec![0.0f32; HIDDEN_SIZE];
    let mut gpu_logits = vec![0.0f32; TEST_VOCAB_SIZE];
    let mut cpu_logits = vec![0.0f32; TEST_VOCAB_SIZE];

    for (step, tok) in [(0usize, TEST_TOKEN_STEP0), (1usize, TEST_TOKEN_STEP1)] {
        let row = usize::try_from(tok).expect("token fits usize");
        model.word_embeddings.dequant_row(row, &mut embedded);
        h_buf.write(&embedded).map_err(compute_err)?;

        let params = ForwardParams {
            region_pool: None,
            kernels: &registry,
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
        let mut cmd = CommandStream::recording(Arc::clone(&ctx)).map_err(compute_err)?;
        model.record_forward(&mut cmd, &params)?;
        cmd.submit_and_wait().map_err(compute_err)?;
        out_logits_buf
            .read_into(&mut gpu_logits)
            .map_err(compute_err)?;

        model.forward(&[tok], &mut cpu_state, &mut cpu_logits)?;

        let rel = tolerance::rel_l2(&gpu_logits, &cpu_logits);
        assert!(
            rel <= tolerance::TOL_QMV_CPU_GPU_F32,
            "step {step}: GPU 6-slot parallel qmv_packed_lora diverged from CPU reference (rel_l2={rel})"
        );
    }
    Ok(())
}

#[test]
fn test_pure_vram_reserve_spills_large_storage_to_mapped_gtt_and_restores() {
    let ctx = Context::new().expect("Vulkan Context::new must succeed");
    let dev: &dyn ComputeDevice = &ctx;

    dev.set_pure_vram_reserve_bytes(FORCE_SPILL_RESERVE_BYTES);
    let spilled = dev
        .alloc(&BufferDesc {
            size_bytes: SPILL_TEST_BUFFER_BYTES,
            binding_type: BindingType::Storage,
            label: None,
            host_visible: false,
        })
        .expect("spilled GTT storage allocation must succeed");
    dev.set_pure_vram_reserve_bytes(0);

    if dev.caps().kind_hint == gpu_compute::DeviceKindHint::DiscreteGpu {
        assert!(
            spilled.host_ptr(0).is_some(),
            "discrete GPU storage allocation under pure-VRAM reserve must spill to host-mapped GTT"
        );
    }

    let pattern: Vec<u8> = (0..usize::try_from(SPILL_TEST_BUFFER_BYTES).expect("fits usize"))
        .map(|i| u8::try_from(i % 251).expect("prime modulus < 256"))
        .collect();
    spilled
        .write_bytes(0, &pattern)
        .expect("GTT write_bytes must succeed");
    let mut readback = vec![0u8; pattern.len()];
    spilled
        .read_bytes(0, &mut readback)
        .expect("GTT read_bytes must succeed");
    assert_eq!(readback, pattern);
}

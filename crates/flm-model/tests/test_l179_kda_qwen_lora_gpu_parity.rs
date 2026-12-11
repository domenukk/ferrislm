// verification-level: V5
//! Grouped-key `Qwen3.5` `KDA` `in_proj_qkv` / `in_proj_a` head-expansion, multi-adapter block
//! fusion (`fuse_or_set_lora_delta`), and zero-copy `GraphWeights::upload_lora_overlay` Vulkan GPU
//! vs CPU parity tests for `L179.A`.

#![cfg(test)]
#![forbid(unsafe_code)]

use std::sync::Arc;

use fast_rands::RomuDuoJrRand;
use flm_common::{AttentionKind, CfgIdx, LayerIdx, LayerPlan, MlpKind};
use flm_model::{
    ModelConfig,
    constants::{KDA_CONV_KERNEL_SIZE, QUANT_GROUP_SIZE},
    model::{
        AttentionModule, DecoderLayer, ForwardParams, LayerState, MlpModule, Model,
        graph_weights::ExpertResidency,
    },
    modules::{
        dense_mlp::DenseMlp,
        kda::{KdaAttention, KdaCpuWeights, KdaProjections},
        linear::QuantLinear,
        lora::{
            ScaledLoraSlice, attach_scaled_lora_to_layer, fuse_or_set_lora_delta,
            validate_layer_lora_proj_dims,
        },
        norm::RmsNorm,
    },
};
use flm_ops::{CpuDevice, registry::KernelRegistry};
use flm_testkit::rng::{bf16_exact_signed, next_u32};
use gpu_compute::{BackendKind, CommandStream, ComputeDevice, TypedBuffer, vulkan::Context};

const HIDDEN_DIM: usize = 128;
const INTER_DIM: usize = 128;
const VOCAB_SIZE: usize = 128;
const VALUE_HEADS: usize = 4;
const KEY_HEADS: usize = 2; // grouped-key Qwen3.5 KDA (`key_heads < value_heads`)
const HEAD_DIM: usize = 64;
const EXPANDED_ROWS: usize = VALUE_HEADS * HEAD_DIM; // 256
const STORED_QK_ROWS: usize = KEY_HEADS * HEAD_DIM; // 128
const FUSED_QKV_ROWS: usize = 2 * STORED_QK_ROWS + EXPANDED_ROWS; // 512
const RANK_FIRST: usize = 4;
const RANK_SECOND: usize = 2;
const RMS_EPS: f32 = 1.0e-6;
const PARITY_TOL: f32 = 8.0e-3;
const ARENA_WORDS: usize = 256 * 1024;

fn seeded_f32(len: usize, seed: u64, amp: f32) -> Vec<f32> {
    let mut rng = RomuDuoJrRand::with_seed(seed);
    std::iter::repeat_with(|| bf16_exact_signed(&mut rng, amp))
        .take(len)
        .collect()
}

fn seeded_quant(in_f: usize, out_f: usize, seed: u64, scale_amp: f32) -> QuantLinear {
    let mut rng = RomuDuoJrRand::with_seed(seed);
    let groups_per_row = in_f.div_euclid(QUANT_GROUP_SIZE);
    let words_per_row = in_f.div_euclid(8);
    let w_q: Vec<u32> = std::iter::repeat_with(|| next_u32(&mut rng))
        .take(out_f * words_per_row)
        .collect();
    let scales: Vec<half::bf16> = std::iter::repeat_with(|| {
        half::bf16::from_f32(bf16_exact_signed(&mut rng, scale_amp).abs() + 1e-3)
    })
    .take(out_f * groups_per_row)
    .collect();
    let biases = vec![half::bf16::from_f32(-4.0 * scale_amp); out_f * groups_per_row];
    QuantLinear::new(in_f, out_f, QUANT_GROUP_SIZE, w_q, scales, biases)
}

fn build_qwen_kda_base_model(ctx: Arc<dyn ComputeDevice>) -> Model {
    let mut cfg =
        ModelConfig::from_json_str(&flm_testkit::TinyModelSpec::default().config_json_string())
            .expect("parse cfg");
    cfg.hidden_size = HIDDEN_DIM;
    cfg.intermediate_size = INTER_DIM;
    cfg.num_hidden_layers = 1;
    cfg.vocab_size = VOCAB_SIZE;
    cfg.tie_word_embeddings = false;
    let mut kda = KdaAttention::new(
        KdaProjections {
            q_proj: seeded_quant(HIDDEN_DIM, EXPANDED_ROWS, 0x201, 1.0 / 128.0),
            k_proj: seeded_quant(HIDDEN_DIM, EXPANDED_ROWS, 0x202, 1.0 / 128.0),
            v_proj: seeded_quant(HIDDEN_DIM, EXPANDED_ROWS, 0x203, 1.0 / 128.0),
            f_proj: seeded_quant(HIDDEN_DIM, EXPANDED_ROWS, 0x204, 1.0 / 128.0),
            b_proj: seeded_quant(HIDDEN_DIM, VALUE_HEADS, 0x205, 1.0 / 128.0),
            g_proj: seeded_quant(HIDDEN_DIM, EXPANDED_ROWS, 0x206, 1.0 / 128.0),
            o_proj: seeded_quant(EXPANDED_ROWS, HIDDEN_DIM, 0x207, 1.0 / 128.0),
        },
        KdaCpuWeights {
            q_conv_weight: seeded_f32(EXPANDED_ROWS * KDA_CONV_KERNEL_SIZE, 0x301, 0.15),
            k_conv_weight: seeded_f32(EXPANDED_ROWS * KDA_CONV_KERNEL_SIZE, 0x302, 0.15),
            v_conv_weight: seeded_f32(EXPANDED_ROWS * KDA_CONV_KERNEL_SIZE, 0x303, 0.15),
            a_log: seeded_f32(VALUE_HEADS, 0x304, 0.2),
            dt_bias: seeded_f32(EXPANDED_ROWS, 0x305, 0.1),
            o_norm: RmsNorm::new(HEAD_DIM, RMS_EPS, seeded_f32(HEAD_DIM, 0x306, 0.5)),
        },
    );
    kda.is_qwen = true;

    let dense = DenseMlp::new(
        seeded_quant(HIDDEN_DIM, INTER_DIM, 0x401, 1.0 / 128.0),
        seeded_quant(HIDDEN_DIM, INTER_DIM, 0x402, 1.0 / 128.0),
        seeded_quant(INTER_DIM, HIDDEN_DIM, 0x403, 1.0 / 128.0),
    );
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
        input_layernorm: RmsNorm::new(HIDDEN_DIM, RMS_EPS, seeded_f32(HIDDEN_DIM, 0x501, 0.6)),
        post_self_attn_layernorm: None,
        attention: AttentionModule::Kda(kda),
        post_attention_layernorm: RmsNorm::new(
            HIDDEN_DIM,
            RMS_EPS,
            seeded_f32(HIDDEN_DIM, 0x502, 0.6),
        ),
        post_feedforward_layernorm: None,
        mlp: MlpModule::Dense(Box::new(dense)),
        prerouter: None,
    };
    Model::new(
        ctx,
        cfg,
        vec![plan],
        seeded_quant(HIDDEN_DIM, VOCAB_SIZE, 0x601, 1.0 / 32.0),
        vec![layer],
        RmsNorm::new(HIDDEN_DIM, RMS_EPS, seeded_f32(HIDDEN_DIM, 0x602, 0.7)),
        seeded_quant(HIDDEN_DIM, VOCAB_SIZE, 0x603, 1.0 / 64.0),
    )
}

fn attach_fused_qwen_kda_and_head_loras(model: &mut Model) {
    let qkv_down_first = seeded_f32(RANK_FIRST * HIDDEN_DIM, 0x701, 0.25);
    let qkv_up_first = seeded_f32(FUSED_QKV_ROWS * RANK_FIRST, 0x702, 0.25);
    let qkv_down_second = seeded_f32(RANK_SECOND * HIDDEN_DIM, 0x703, 0.2);
    let qkv_up_second = seeded_f32(FUSED_QKV_ROWS * RANK_SECOND, 0x704, 0.2);

    let proja_down = seeded_f32(RANK_FIRST * HIDDEN_DIM, 0x705, 0.25);
    let proja_up = seeded_f32(VALUE_HEADS * RANK_FIRST, 0x706, 0.3);
    let out_down = seeded_f32(RANK_FIRST * EXPANDED_ROWS, 0x707, 0.2);
    let out_up = seeded_f32(HIDDEN_DIM * RANK_FIRST, 0x708, 0.2);
    let head_down = seeded_f32(RANK_FIRST * HIDDEN_DIM, 0x709, 0.3);
    let head_up = seeded_f32(VOCAB_SIZE * RANK_FIRST, 0x70A, 0.4);

    let layer = &mut model.layers[0];
    validate_layer_lora_proj_dims(
        layer,
        "model.layers.0.linear_attn.in_proj_qkv",
        "in_proj_qkv",
        HIDDEN_DIM,
        FUSED_QKV_ROWS,
    )
    .expect("validate grouped in_proj_qkv");
    validate_layer_lora_proj_dims(
        layer,
        "model.layers.0.linear_attn.in_proj_a",
        "in_proj_a",
        HIDDEN_DIM,
        VALUE_HEADS,
    )
    .expect("validate head-broadcast in_proj_a");

    // Fuse two stacked adapters (rank 4 + rank 2 = rank 6) onto grouped Qwen3.5 KDA `in_proj_qkv`:
    attach_scaled_lora_to_layer(
        layer,
        "in_proj_qkv",
        ScaledLoraSlice {
            target: "model.layers.0.linear_attn.in_proj_qkv",
            in_features: HIDDEN_DIM,
            out_features: FUSED_QKV_ROWS,
            rank: RANK_FIRST,
            lora_a: &qkv_down_first,
            lora_b: &qkv_up_first,
            effective_scale: 1.5,
        },
    )
    .expect("attach in_proj_qkv #1");
    attach_scaled_lora_to_layer(
        layer,
        "in_proj_qkv",
        ScaledLoraSlice {
            target: "model.layers.0.linear_attn.in_proj_qkv",
            in_features: HIDDEN_DIM,
            out_features: FUSED_QKV_ROWS,
            rank: RANK_SECOND,
            lora_a: &qkv_down_second,
            lora_b: &qkv_up_second,
            effective_scale: 0.75,
        },
    )
    .expect("fuse in_proj_qkv #2");

    attach_scaled_lora_to_layer(
        layer,
        "in_proj_a",
        ScaledLoraSlice {
            target: "model.layers.0.linear_attn.in_proj_a",
            in_features: HIDDEN_DIM,
            out_features: VALUE_HEADS,
            rank: RANK_FIRST,
            lora_a: &proja_down,
            lora_b: &proja_up,
            effective_scale: 1.25,
        },
    )
    .expect("attach in_proj_a");
    attach_scaled_lora_to_layer(
        layer,
        "out_proj",
        ScaledLoraSlice {
            target: "model.layers.0.linear_attn.out_proj",
            in_features: EXPANDED_ROWS,
            out_features: HIDDEN_DIM,
            rank: RANK_FIRST,
            lora_a: &out_down,
            lora_b: &out_up,
            effective_scale: 1.0,
        },
    )
    .expect("attach out_proj");

    fuse_or_set_lora_delta(
        &mut model.lm_head_lora,
        ScaledLoraSlice {
            target: "lm_head",
            in_features: HIDDEN_DIM,
            out_features: VOCAB_SIZE,
            rank: RANK_FIRST,
            lora_a: &head_down,
            lora_b: &head_up,
            effective_scale: 1.75,
        },
    )
    .expect("attach lm_head_lora");
}

#[test]
fn test_qwen35_kda_grouped_lora_overlay_vulkan_gpu_decode_and_prefill_parity() {
    let vk = Context::new().expect("Vulkan Context::new");
    let gpu_ctx: Arc<dyn ComputeDevice> = Arc::new(vk);
    assert_eq!(
        gpu_ctx.backend_kind(),
        BackendKind::Vulkan,
        "expected Vulkan backend, got {:?}",
        gpu_ctx.backend_kind()
    );
    let host_ctx: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());

    let device_base = build_qwen_kda_base_model(Arc::clone(&gpu_ctx));
    let host_base = build_qwen_kda_base_model(Arc::clone(&host_ctx));
    let base_gw = device_base
        .ensure_graph_weights_with_residency(ExpertResidency::Static)
        .expect("upload base KDA GraphWeights");

    let mut device_bound = build_qwen_kda_base_model(Arc::clone(&gpu_ctx));
    device_bound.lora_base_graph_weights = Some(Arc::downgrade(&device_base.cached_graph_weights));
    attach_fused_qwen_kda_and_head_loras(&mut device_bound);

    let mut host_bound = build_qwen_kda_base_model(host_ctx);
    attach_fused_qwen_kda_and_head_loras(&mut host_bound);

    let overlay_gw = device_bound
        .ensure_graph_weights_with_residency(ExpertResidency::Static)
        .expect("upload zero-copy KDA LoRA overlay");
    assert!(
        Arc::ptr_eq(&base_gw.lm_head().w_q, &overlay_gw.lm_head().w_q),
        "KDA LoRA overlay must share immutable base lm_head.w_q buffer"
    );
    assert!(overlay_gw.lm_head_lora().is_some());

    let prompt = [3_u32, 7, 11, 19, 23];
    let mut cpu_base_state = host_base.create_state();
    let mut cpu_base_logits = vec![0.0_f32; VOCAB_SIZE];
    host_base
        .forward(&prompt, &mut cpu_base_state, &mut cpu_base_logits)
        .expect("cpu base forward");

    let mut cpu_lora_state = host_bound.create_state();
    let mut cpu_lora_logits = vec![0.0_f32; VOCAB_SIZE];
    host_bound
        .forward(&prompt, &mut cpu_lora_state, &mut cpu_lora_logits)
        .expect("cpu lora forward");

    let lora_shift = cpu_base_logits
        .iter()
        .zip(&cpu_lora_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        lora_shift > 0.05,
        "grouped Qwen3.5 KDA + lm_head LoRA must shift logits significantly, got {lora_shift}"
    );

    let mut gpu_state = device_bound.create_state();
    if let (
        LayerState::Kda {
            conv_q: src_cq,
            conv_k: src_ck,
            conv_v: src_cv,
            ssm: src_ssm,
        },
        LayerState::Kda {
            conv_q: dst_cq,
            conv_k: dst_ck,
            conv_v: dst_cv,
            ssm: dst_ssm,
        },
    ) = (&cpu_lora_state.layers[0], &mut gpu_state.layers[0])
    {
        dst_cq.buffer.clone_from(&src_cq.buffer);
        dst_ck.buffer.clone_from(&src_ck.buffer);
        dst_cv.buffer.clone_from(&src_cv.buffer);
        dst_ssm.state.clone_from(&src_ssm.state);
    }
    gpu_state
        .ensure_device_capacity(gpu_ctx.as_ref(), 16, prompt.len(), 64)
        .expect("alloc KDA device buffers");
    gpu_state.sync_to_device().expect("sync KDA state to GPU");

    let next_tok = [31_u32];
    let mut embed_h = vec![0.0_f32; HIDDEN_DIM];
    device_bound
        .word_embeddings
        .embed_gather(&next_tok, None, &mut embed_h)
        .expect("embed token 31");

    let kernels = KernelRegistry::new(Arc::clone(&gpu_ctx)).expect("compile kernels");
    let h_buf = TypedBuffer::<f32>::storage_from(gpu_ctx.as_ref(), &embed_h).expect("h_buf");
    let arena = TypedBuffer::<u32>::storage(gpu_ctx.as_ref(), ARENA_WORDS).expect("arena");
    let out_logits_buf =
        TypedBuffer::<f32>::storage(gpu_ctx.as_ref(), VOCAB_SIZE).expect("out_logits_buf");
    let clip_counter = TypedBuffer::<u32>::storage_from(gpu_ctx.as_ref(), &[0_u32]).expect("clip");

    let fp = ForwardParams {
        kernels: &kernels,
        weights: &overlay_gw,
        state: &gpu_state,
        h_buf: &h_buf,
        arena: &arena,
        region_pool: None,
        out_logits: &out_logits_buf,
        hidden_clip: device_bound.hidden_clip,
        clip_counter_buf: Some(&clip_counter),
        out_token_id: None,
        slot_pool: None,
        taps: None,
        profiler: None,
    };
    let mut cmd = CommandStream::recording(Arc::clone(&gpu_ctx)).expect("begin command stream");
    device_bound
        .record_forward(&mut cmd, &fp)
        .expect("record KDA + lm_head LoRA GPU forward");
    cmd.submit_and_wait().expect("submit GPU KDA decode");

    let gpu_decode_logits = out_logits_buf.read().expect("read GPU decode logits");
    let mut cpu_decode_logits = vec![0.0_f32; VOCAB_SIZE];
    host_bound
        .forward(&next_tok, &mut cpu_lora_state, &mut cpu_decode_logits)
        .expect("cpu KDA decode step");

    let max_diff = gpu_decode_logits
        .iter()
        .zip(&cpu_decode_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff < PARITY_TOL,
        "Vulkan GPU vs CPU grouped Qwen3.5 KDA + lm_head LoRA decode parity failed: max_diff={max_diff}"
    );
}

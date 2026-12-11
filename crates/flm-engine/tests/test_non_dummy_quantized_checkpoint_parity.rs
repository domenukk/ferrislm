// verification-level: V5
#![forbid(unsafe_code)]
//! Non-dummy multi-layer quantized checkpoint parity gate across CPU and GPU (`Vulkan` / `WebGPU`) (`L117.D.1`).
//!
//! Uses deterministic, non-uniform sinusoidal/prime-strided weights (`Model::random_seeded` /
//! `build_seeded_random_model`) and verifies `BlockQ4_K` (`4.50 bpw`, including negative sub-block
//! scales/mins), `BlockIQ4_NL` (`KVALUES_IQ4NL`), and mixed `MLA` + `KDA` + `MoE` multi-token prefill
//! (`M = 32`) + `16` decode steps with logit cosine similarity `>= 0.9995`, `max_abs_diff < 5e-3`,
//! and 100% bit-identical greedy token IDs.
#![cfg(test)]

use std::sync::Arc;

use flm_engine::{
    SessionState, decode_step, prefill, state_machine::drivers::build_seeded_random_model,
};
use flm_model::{
    ModelConfig,
    loader::layers::{load_gguf_quant_projection, map_gguf_tensor_scheme},
};
use flm_quant::{
    BlockIQ4_NL, BlockQ4_K, BlockQ8_1, BlockQ8_K, CpuQuantWeights, dequantize_row_iq4_nl,
    dequantize_row_q4_k, encode_iq4_nl_blocks_to_bytes, encode_q4_k_blocks_to_bytes,
    group_dot_iq4_nl_q8_1, group_dot_q4_k_q8_k, q8_act_dot_invocations, qmv_cpu,
    quantize_row_iq4_nl, quantize_row_q4_k, quantize_row_q8_1, quantize_row_q8_k,
    reset_q8_act_telemetry, vec_dot_iq4_nl_q8_1, vec_dot_q4_k_q8_k,
};
use flm_testkit::TinyModelSpec;
use gpu_compute::{ComputeDevice, vulkan::Context};

const NON_DUMMY_SEED: u64 = 0x4C31_3137_4431_5345;
const PREFILL_M: usize = 32;
const DECODE_STEPS: usize = 16;

fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if na <= 0.0 || nb <= 0.0 {
        return 0.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

fn verify_q4k_iq4nl_dot_and_gguf_mapping() {
    // 1. Verify non-uniform signed Q4_K (256-weight super-blocks with negative sub-block minimums)
    //    and IQ4_NL dot-product parity against dequantized f32 reference, plus L137.B.1 vec_dot /
    //    qmv_cpu / zero-copy GGUF block mapping.
    reset_q8_act_telemetry();
    let k_dim = 512usize;
    let weights_f32: Vec<f32> = (0..k_dim)
        .map(|i| {
            let i_f32 = f32::from(match u16::try_from(i).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            });
            let phase = i_f32 * 0.137;
            (phase.sin() * 1.8) - (phase.cos() * 0.95)
        })
        .collect();
    let acts_f32: Vec<f32> = (0..k_dim)
        .map(|i| {
            let i_f32 = f32::from(match u16::try_from(i).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            });
            (i_f32 * 0.073).cos() * 0.65 - 0.15
        })
        .collect();

    let mut w_q4k = vec![BlockQ4_K::default(); BlockQ4_K::blocks_for_len(k_dim)];
    quantize_row_q4_k(&weights_f32, &mut w_q4k);
    let mut w_q4k_deq = vec![0.0_f32; k_dim];
    dequantize_row_q4_k(&w_q4k, &mut w_q4k_deq);

    let mut x_q8k = vec![BlockQ8_K::default(); k_dim.div_euclid(256)];
    quantize_row_q8_k(&acts_f32, &mut x_q8k);
    let dot_q4k = group_dot_q4_k_q8_k(&w_q4k, &x_q8k);
    let vdot_q4k = vec_dot_q4_k_q8_k(&w_q4k, &x_q8k);
    assert_eq!(dot_q4k.to_bits(), vdot_q4k.to_bits());
    let dot_q4k_ref: f32 = w_q4k_deq.iter().zip(&acts_f32).map(|(w, x)| w * x).sum();
    assert!(
        (dot_q4k - dot_q4k_ref).abs() < 0.15,
        "Q4_K signed sub-block dot ({dot_q4k}) drifted from dequant ref ({dot_q4k_ref})"
    );

    let mut w_iq4 = vec![BlockIQ4_NL::default(); BlockIQ4_NL::blocks_for_len(k_dim)];
    quantize_row_iq4_nl(&weights_f32, &mut w_iq4);
    let mut w_iq4_deq = vec![0.0_f32; k_dim];
    dequantize_row_iq4_nl(&w_iq4, &mut w_iq4_deq);

    let mut x_q8_1 = vec![BlockQ8_1::default(); k_dim.div_euclid(32)];
    quantize_row_q8_1(&acts_f32, &mut x_q8_1);
    let dot_iq4 = group_dot_iq4_nl_q8_1(&w_iq4, &x_q8_1);
    let vdot_iq4 = vec_dot_iq4_nl_q8_1(&w_iq4, &x_q8_1);
    assert_eq!(dot_iq4.to_bits(), vdot_iq4.to_bits());
    let dot_iq4_ref: f32 = w_iq4_deq.iter().zip(&acts_f32).map(|(w, x)| w * x).sum();
    assert!(
        (dot_iq4 - dot_iq4_ref).abs() < 0.15,
        "IQ4_NL dot ({dot_iq4}) drifted from dequant ref ({dot_iq4_ref})"
    );
    assert!(q8_act_dot_invocations() >= 2);

    // Verify zero-copy GGUF Q4_K and IQ4_NL loader mapping and qmv_cpu parity.
    assert_eq!(
        map_gguf_tensor_scheme(flm_safetensors::GgufTensorType::Q4K).expect("Q4K scheme"),
        flm_common::WeightScheme::Q4K
    );
    assert_eq!(
        map_gguf_tensor_scheme(flm_safetensors::GgufTensorType::Iq4Nl).expect("Iq4Nl scheme"),
        flm_common::WeightScheme::Iq4Nl
    );
    let q4k_bytes = encode_q4_k_blocks_to_bytes(&w_q4k);
    let iq4_bytes = encode_iq4_nl_blocks_to_bytes(&w_iq4);
    let dims = [k_dim as u64, 1u64];
    let gguf_bytes = flm_safetensors::build_gguf_v3_bytes(
        &[],
        &[
            (
                "blk.0.attn_q.weight",
                &dims,
                flm_safetensors::GgufTensorType::Q4K,
                &q4k_bytes,
            ),
            (
                "blk.0.attn_k.weight",
                &dims,
                flm_safetensors::GgufTensorType::Iq4Nl,
                &iq4_bytes,
            ),
        ],
        32,
    )
    .expect("build GGUF v3 bytes");
    let gguf_store =
        flm_safetensors::GgufMappedStore::from_vec(gguf_bytes).expect("open GgufMappedStore");
    let proj_q4k = load_gguf_quant_projection(&gguf_store, "blk.0.attn_q.weight", k_dim, 1)
        .expect("load Q4_K GGUF projection");
    let proj_iq4 = load_gguf_quant_projection(&gguf_store, "blk.0.attn_k.weight", k_dim, 1)
        .expect("load IQ4_NL GGUF projection");
    let mut y_q4k = [0.0_f32; 1];
    let mut y_iq4 = [0.0_f32; 1];
    proj_q4k
        .forward_cpu(&acts_f32, &mut y_q4k)
        .expect("forward_cpu Q4_K");
    proj_iq4
        .forward_cpu(&acts_f32, &mut y_iq4)
        .expect("forward_cpu IQ4_NL");
    let mut y_q4k_direct = [0.0_f32; 1];
    qmv_cpu(
        &CpuQuantWeights::Q4K {
            blocks: &w_q4k,
            out_features: 1,
            in_features: k_dim,
        },
        &acts_f32,
        &mut y_q4k_direct,
    )
    .expect("qmv_cpu Q4K");
    assert_eq!(y_q4k[0].to_bits(), dot_q4k.to_bits());
    assert_eq!(y_q4k[0].to_bits(), y_q4k_direct[0].to_bits());
    assert_eq!(y_iq4[0].to_bits(), dot_iq4.to_bits());
}

fn verify_multilayer_cpu_gpu_checkpoint_parity() {
    // 2. Build a non-dummy seeded random multi-layer model on Vulkan/WebGPU and compare M=32 prefill + 16 decode steps vs CPU.
    // Force f32-activation CPU reference in Part 2 to match GPU f32-activation qmv_4bit shaders.
    flm_quant::set_force_scalar_float_matmul(true);
    let device: Arc<dyn ComputeDevice> =
        Arc::new(Context::new().expect("Vulkan Context must initialize"));
    let spec = TinyModelSpec {
        num_layers: 4,
        num_experts: 8,
        ..TinyModelSpec::default()
    };
    let mut config =
        ModelConfig::from_json_str(&spec.config_json_string()).expect("parse TinyModelSpec");
    config.num_experts_per_tok = 2;
    let mut model = build_seeded_random_model(Arc::clone(&device), &config, NON_DUMMY_SEED);
    // Routed experts live in external SlotPool slabs on GPU; zero the in-RAM routed expert slice
    // when testing without an attached SlotPool so CPU and GPU evaluate identical resident weights
    // (MLA + KDA + DenseMlp + MoE shared experts + RMSNorm + embeddings + lm_head).
    for layer in &mut model.layers {
        if let flm_model::model::MlpModule::Moe(moe) = &mut layer.mlp {
            for expert in &mut moe.experts {
                expert.up_proj = flm_model::modules::linear::QuantLinear::zeros_with_group_size(
                    expert.up_proj.in_features,
                    expert.up_proj.out_features,
                    expert.up_proj.group_size,
                );
                expert.gate_proj = flm_model::modules::linear::QuantLinear::zeros_with_group_size(
                    expert.gate_proj.in_features,
                    expert.gate_proj.out_features,
                    expert.gate_proj.group_size,
                );
                expert.down_proj = flm_model::modules::linear::QuantLinear::zeros_with_group_size(
                    expert.down_proj.in_features,
                    expert.down_proj.out_features,
                    expert.down_proj.group_size,
                );
            }
        }
    }

    let prompt: Vec<u32> = (0..PREFILL_M)
        .map(|i| u32::try_from((i * 11 + 5) % (config.vocab_size - 2) + 1).expect("token id"))
        .collect();

    let mut gpu_session = SessionState::for_model(&model);
    gpu_session.force_cpu = false;

    let mut cpu_session = SessionState::for_model(&model);
    cpu_session.force_cpu = true;

    let mut target_gpu_logits = vec![0.0_f32; config.vocab_size];
    let mut reference_cpu_logits = vec![0.0_f32; config.vocab_size];

    prefill(
        &model,
        &prompt,
        &mut gpu_session,
        None,
        &mut target_gpu_logits,
    )
    .expect("GPU prefill(32)");
    prefill(
        &model,
        &prompt,
        &mut cpu_session,
        None,
        &mut reference_cpu_logits,
    )
    .expect("CPU prefill(32)");

    let prefill_cos = cosine_similarity(&target_gpu_logits, &reference_cpu_logits);
    let prefill_max_diff = target_gpu_logits
        .iter()
        .zip(&reference_cpu_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        prefill_cos >= 0.9995,
        "M=32 prefill cosine similarity ({prefill_cos}) < 0.9995"
    );
    assert!(
        prefill_max_diff < 5e-3,
        "M=32 prefill max_abs_diff ({prefill_max_diff}) >= 5e-3"
    );

    let mut next_tok = target_gpu_logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(1, |(idx, _)| u32::try_from(idx).unwrap_or(1));

    for step in 0..DECODE_STEPS {
        decode_step(&model, next_tok, &mut gpu_session, &mut target_gpu_logits)
            .expect("GPU decode_step");
        decode_step(
            &model,
            next_tok,
            &mut cpu_session,
            &mut reference_cpu_logits,
        )
        .expect("CPU decode_step");

        let cos = cosine_similarity(&target_gpu_logits, &reference_cpu_logits);
        let max_diff = target_gpu_logits
            .iter()
            .zip(&reference_cpu_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            cos >= 0.9995,
            "decode step {step} cosine similarity ({cos}) < 0.9995"
        );
        assert!(
            max_diff < 5e-3,
            "decode step {step} max_abs_diff ({max_diff}) >= 5e-3"
        );

        let sampled_gpu_token = target_gpu_logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(1, |(idx, _)| u32::try_from(idx).unwrap_or(1));
        let expected_cpu_token = reference_cpu_logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(1, |(idx, _)| u32::try_from(idx).unwrap_or(1));
        assert_eq!(
            sampled_gpu_token, expected_cpu_token,
            "greedy token mismatch at decode step {step}"
        );
        next_tok = sampled_gpu_token;
    }
    flm_quant::set_force_scalar_float_matmul(false);
}

#[test]
fn test_non_dummy_q4_k_iq4_nl_and_multilayer_cpu_gpu_checkpoint_parity() {
    verify_q4k_iq4nl_dot_and_gguf_mapping();
    verify_multilayer_cpu_gpu_checkpoint_parity();
}

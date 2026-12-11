//! Deterministic pseudo-random [`Model`] construction for benchmarks and parity tests.

use fast_rands::Rand;
use flm_model::model::Model;

const SEED_PRNG_MODULUS: u64 = 100;
const SEED_ROUTER_MODULUS: u64 = 1000;
const SEED_NORM_MODULUS: u64 = 21;
const SEED_NIBBLE_MODULUS: u64 = 14;
const SEED_WORDS_NIBBLES: usize = 8;
const SEED_BASE_SCALE: f32 = 0.012;
const SEED_SCALE_STEP: f32 = 0.0003;
const SEED_MIDPOINT_NIBBLE: f32 = 7.5;
const SEED_BIAS_JITTER_STEP: f32 = 0.0001;
const SEED_BIAS_CENTER: f32 = 50.0;
const SEED_ROUTER_CENTER: f32 = 500.0;
const SEED_ROUTER_SCALE: f32 = 0.001;
const SEED_EXPERT_BIAS_SCALE: f32 = 0.0002;
const SEED_NORM_CENTER: f32 = 10.0;
const SEED_NORM_STEP: f32 = 0.01;
const SEED_CONV_MODULUS: u64 = 200;
const SEED_CONV_CENTER: f32 = 100.0;
const SEED_CONV_SCALE: f32 = 0.001;

fn seeded_rng_f32(rng: &mut fast_rands::RomuDuoJrRand, modulus: u64) -> f32 {
    let rem = (rng.next() & 0xFFFF_FFFF) % modulus;
    let bytes = rem.to_le_bytes();
    f32::from(u16::from_le_bytes([bytes[0], bytes[1]]))
}

fn randomize_quant_linear(
    q: &mut flm_model::modules::linear::QuantLinear,
    rng: &mut fast_rands::RomuDuoJrRand,
) {
    let words = q.w_q.as_slice().len();
    let groups = q.scales.as_slice().len();
    let mut w_q = Vec::with_capacity(words);
    for _ in 0..words {
        let mut packed = 0u32;
        for nib_idx in 0..SEED_WORDS_NIBBLES {
            let nib_val = 1u32 + ((rng.next() % SEED_NIBBLE_MODULUS) as u32);
            packed |= (nib_val & 0xF) << (nib_idx * 4);
        }
        w_q.push(packed);
    }
    let mut scales = Vec::with_capacity(groups);
    let mut biases = Vec::with_capacity(groups);
    for _ in 0..groups {
        let scale = SEED_BASE_SCALE + seeded_rng_f32(rng, SEED_PRNG_MODULUS) * SEED_SCALE_STEP;
        let jitter =
            (seeded_rng_f32(rng, SEED_PRNG_MODULUS) - SEED_BIAS_CENTER) * SEED_BIAS_JITTER_STEP;
        let bias = -SEED_MIDPOINT_NIBBLE * scale + jitter;
        scales.push(half::bf16::from_f32(scale));
        biases.push(half::bf16::from_f32(bias));
    }
    *q = flm_model::modules::linear::QuantLinear::new(
        q.in_features,
        q.out_features,
        q.group_size,
        w_q,
        scales,
        biases,
    );
}

fn randomize_rms_norm(
    norm: &mut flm_model::modules::norm::RmsNorm,
    rng: &mut fast_rands::RomuDuoJrRand,
) {
    for w in &mut norm.weight {
        let delta = (seeded_rng_f32(rng, SEED_NORM_MODULUS) - SEED_NORM_CENTER) * SEED_NORM_STEP;
        *w = 1.0 + delta;
    }
}

fn seeded_conv_val(rng: &mut fast_rands::RomuDuoJrRand) -> f32 {
    (seeded_rng_f32(rng, SEED_CONV_MODULUS) - SEED_CONV_CENTER) * SEED_CONV_SCALE
}

fn fill_seeded_conv(slice: &mut [f32], rng: &mut fast_rands::RomuDuoJrRand) {
    for w in slice {
        *w = seeded_conv_val(rng);
    }
}

fn seeded_conv_vec(len: usize, rng: &mut fast_rands::RomuDuoJrRand) -> Vec<f32> {
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        out.push(seeded_conv_val(rng));
    }
    out
}

fn randomize_attention_module(
    attention: &mut flm_model::model::AttentionModule,
    rng: &mut fast_rands::RomuDuoJrRand,
) {
    match attention {
        flm_model::model::AttentionModule::Mla(mla) => {
            randomize_quant_linear(&mut mla.q_a_proj, rng);
            randomize_rms_norm(&mut mla.q_a_layernorm, rng);
            randomize_quant_linear(&mut mla.q_b_proj, rng);
            randomize_quant_linear(&mut mla.kv_a_proj_with_mqa, rng);
            randomize_rms_norm(&mut mla.kv_a_layernorm, rng);
            randomize_quant_linear(&mut mla.kv_b_proj, rng);
            if let Some(g) = &mut mla.g_proj {
                randomize_quant_linear(g, rng);
            }
            randomize_quant_linear(&mut mla.dense, rng);
        }
        flm_model::model::AttentionModule::Gqa(gqa) => {
            randomize_quant_linear(&mut gqa.q_proj, rng);
            randomize_quant_linear(&mut gqa.k_proj, rng);
            randomize_quant_linear(&mut gqa.v_proj, rng);
            randomize_quant_linear(&mut gqa.o_proj, rng);
            if let Some(q_norm) = &mut gqa.q_norm {
                randomize_rms_norm(q_norm, rng);
            }
            if let Some(k_norm) = &mut gqa.k_norm {
                randomize_rms_norm(k_norm, rng);
            }
        }
        flm_model::model::AttentionModule::Kda(kda) => {
            randomize_quant_linear(&mut kda.q_proj, rng);
            randomize_quant_linear(&mut kda.k_proj, rng);
            randomize_quant_linear(&mut kda.v_proj, rng);
            randomize_quant_linear(&mut kda.f_proj, rng);
            randomize_quant_linear(&mut kda.b_proj, rng);
            randomize_quant_linear(&mut kda.g_proj, rng);
            randomize_quant_linear(&mut kda.o_proj, rng);
            fill_seeded_conv(&mut kda.q_conv_weight, rng);
            fill_seeded_conv(&mut kda.k_conv_weight, rng);
            fill_seeded_conv(&mut kda.v_conv_weight, rng);
        }
        flm_model::model::AttentionModule::Mamba2(m2) => {
            fill_seeded_conv(&mut m2.in_proj, rng);
            fill_seeded_conv(&mut m2.conv1d, rng);
            fill_seeded_conv(&mut m2.out_proj, rng);
        }
        flm_model::model::AttentionModule::Rwkv7(r7) => {
            fill_seeded_conv(&mut r7.r_proj, rng);
            fill_seeded_conv(&mut r7.k_proj, rng);
            fill_seeded_conv(&mut r7.v_proj, rng);
            fill_seeded_conv(&mut r7.o_proj, rng);
        }
    }
}

fn fill_seeded_router(slice: &mut [f32], rng: &mut fast_rands::RomuDuoJrRand) {
    for w in slice {
        *w = (seeded_rng_f32(rng, SEED_ROUTER_MODULUS) - SEED_ROUTER_CENTER) * SEED_ROUTER_SCALE;
    }
}

fn randomize_mlp_module(
    mlp: &mut flm_model::model::MlpModule,
    rng: &mut fast_rands::RomuDuoJrRand,
) {
    match mlp {
        flm_model::model::MlpModule::Dense(dense) => {
            randomize_quant_linear(&mut dense.gate_proj, rng);
            randomize_quant_linear(&mut dense.up_proj, rng);
            randomize_quant_linear(&mut dense.down_proj, rng);
        }
        flm_model::model::MlpModule::Moe(moe) => {
            fill_seeded_router(&mut moe.gate_weight, rng);
            for b in &mut moe.expert_bias {
                *b = (seeded_rng_f32(rng, SEED_CONV_MODULUS) - SEED_CONV_CENTER)
                    * SEED_EXPERT_BIAS_SCALE;
            }
            randomize_quant_linear(&mut moe.shared_up_proj, rng);
            randomize_quant_linear(&mut moe.shared_gate_proj, rng);
            randomize_quant_linear(&mut moe.shared_down_proj, rng);
            if let Some(seg) = &mut moe.shared_expert_gate {
                fill_seeded_router(seg, rng);
            }
            for expert in &mut moe.experts {
                randomize_quant_linear(&mut expert.up_proj, rng);
                randomize_quant_linear(&mut expert.gate_proj, rng);
                randomize_quant_linear(&mut expert.down_proj, rng);
            }
        }
    }
}

fn randomize_layer(
    layer: &mut flm_model::model::DecoderLayer,
    rng: &mut fast_rands::RomuDuoJrRand,
) {
    randomize_rms_norm(&mut layer.input_layernorm, rng);
    randomize_rms_norm(&mut layer.post_attention_layernorm, rng);
    randomize_attention_module(&mut layer.attention, rng);
    randomize_mlp_module(&mut layer.mlp, rng);
}

fn build_synthetic_vision_projector(
    hidden: usize,
    rng: &mut fast_rands::RomuDuoJrRand,
) -> Option<flm_model::modules::vision::VisionPatchProjector> {
    let patch_size = flm_model::model::multimodal::DEFAULT_VISION_PATCH_SIZE;
    let patch_dim = patch_size * patch_size * 3;
    let vision_w = seeded_conv_vec(hidden * patch_dim, rng);
    let mut vision_b = Vec::with_capacity(hidden);
    for _ in 0..hidden {
        vision_b.push(
            (seeded_rng_f32(rng, SEED_CONV_MODULUS) - SEED_CONV_CENTER) * SEED_EXPERT_BIAS_SCALE,
        );
    }
    match flm_model::modules::vision::VisionPatchProjector::new(
        patch_size,
        hidden,
        vision_w,
        Some(vision_b),
    ) {
        Ok(vp) => Some(vp),
        Err(err) => {
            tracing::warn!(error = %err, "Failed to initialize synthetic VisionPatchProjector");
            None
        }
    }
}

fn build_synthetic_audio_encoder(
    hidden: usize,
    rng: &mut fast_rands::RomuDuoJrRand,
) -> Option<flm_model::modules::audio::AudioEncoder> {
    let d_model = 32usize;
    let n_mels = flm_model::model::multimodal::DEFAULT_AUDIO_N_MELS;
    let conv1_w = seeded_conv_vec(d_model * n_mels * 3, rng);
    let conv2_w = seeded_conv_vec(d_model * d_model * 3, rng);
    let mut attn_w = Vec::with_capacity(d_model * d_model);
    let mut ffn_w = Vec::with_capacity(d_model * d_model);
    for _ in 0..(d_model * d_model) {
        attn_w.push(seeded_conv_val(rng));
        ffn_w.push(seeded_conv_val(rng));
    }
    let proj_w = seeded_conv_vec(hidden * d_model, rng);
    let projector = match flm_model::modules::audio::AudioEncoderProjector::new(
        d_model,
        hidden,
        1,
        1,
        proj_w,
        Some(vec![0.0_f32; hidden]),
    ) {
        Ok(p) => p,
        Err(err) => {
            tracing::warn!(error = %err, "Failed to initialize synthetic AudioEncoderProjector");
            return None;
        }
    };
    Some(flm_model::modules::audio::AudioEncoder {
        conv1: flm_model::modules::audio::AudioConv1dLayer {
            in_channels: n_mels,
            out_channels: d_model,
            kernel_size: 3,
            stride: 1,
            padding: 1,
            weights: conv1_w,
            bias: vec![0.0_f32; d_model],
        },
        conv2: flm_model::modules::audio::AudioConv1dLayer {
            in_channels: d_model,
            out_channels: d_model,
            kernel_size: 3,
            stride: 2,
            padding: 1,
            weights: conv2_w,
            bias: vec![0.0_f32; d_model],
        },
        layers: vec![flm_model::modules::audio::AudioTransformerLayer {
            d_model,
            attn_weights: attn_w,
            ffn_weights: ffn_w,
            num_heads: 4,
            k_proj: None,
            v_proj: None,
            o_proj: None,
            conformer_depthwise_conv: None,
        }],
        projector,
    })
}

/// Constructs a full [`Model`] instance with pseudorandom parameter tensors deterministically seeded from `seed`.
///
/// Used in benchmarking and verification suites to simulate realistic multi-layer architectures where
/// perturbations alter model outputs.
#[must_use]
pub fn build_seeded_random_model(
    device: std::sync::Arc<dyn gpu_compute::ComputeDevice>,
    config: &flm_model::ModelConfig,
    seed: u64,
) -> Model {
    let mut rng = fast_rands::RomuDuoJrRand::with_seed(seed.max(1));
    let mut model = flm_model::loader::make_dummy_model(device, config);
    randomize_quant_linear(&mut model.word_embeddings, &mut rng);
    randomize_quant_linear(&mut model.lm_head, &mut rng);
    randomize_rms_norm(&mut model.norm, &mut rng);

    for layer in &mut model.layers {
        randomize_layer(layer, &mut rng);
    }

    model = Model::new(
        std::sync::Arc::clone(&model.context),
        model.config.clone(),
        model.plans.clone(),
        model.word_embeddings,
        model.layers,
        model.norm,
        model.lm_head,
    );

    if let Some(vp) = build_synthetic_vision_projector(config.hidden_size, &mut rng) {
        model = model.with_vision_projector(vp);
    }

    if let Some(audio_encoder) = build_synthetic_audio_encoder(config.hidden_size, &mut rng) {
        model = model.with_audio_encoder(audio_encoder);
    }

    model
}

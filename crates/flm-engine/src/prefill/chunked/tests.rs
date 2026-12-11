use std::sync::Arc;

use fast_rands::RomuDuoJrRand;
use flm_model::{
    MlpModule, ModelConfig, QuantBuffer, QuantLinear, RmsNorm, constants::NIBBLES_PER_U32,
    model::Model,
};
use flm_testkit::{
    TinyModelSpec,
    rng::{bf16_exact_signed, next_u32},
};

use super::{ChunkedPrefill, PrefillChunkSize};
use crate::state::SessionState;

const PARITY_SEED: u64 = 0x5EED_1234_ABCD_0001;
const SCALE_AMPLITUDE: f32 = 0.05;
const BIAS_AMPLITUDE: f32 = 0.02;
const NORM_AMPLITUDE: f32 = 0.5;
const NORM_CENTRE: f32 = 1.0;
const ROUTER_AMPLITUDE: f32 = 1.0;
const ROUTER_BIAS_AMPLITUDE: f32 = 0.25;
const PROMPT_LEN: usize = 12;
const BATCH_PARITY_TOLERANCE: f32 = 2.0e-4;

fn sample_bf16_vec(rng: &mut RomuDuoJrRand, len: usize, amp: f32) -> Vec<half::bf16> {
    (0..len)
        .map(|_idx| {
            bytemuck::cast(flm_quant::convert::f32_to_bf16_bits(bf16_exact_signed(
                rng, amp,
            )))
        })
        .collect()
}

fn randomize_linear(rng: &mut RomuDuoJrRand, l: &mut QuantLinear) {
    let elems = l.out_features.saturating_mul(l.in_features);
    if elems == 0 || l.group_size == 0 {
        return;
    }
    l.w_q = QuantBuffer::Owned(
        (0..elems.div_euclid(NIBBLES_PER_U32))
            .map(|_word_idx| next_u32(rng))
            .collect::<Vec<_>>()
            .into(),
    );
    l.scales = QuantBuffer::Owned(
        sample_bf16_vec(rng, elems.div_euclid(l.group_size), SCALE_AMPLITUDE).into(),
    );
    l.biases = QuantBuffer::Owned(
        sample_bf16_vec(rng, elems.div_euclid(l.group_size), BIAS_AMPLITUDE).into(),
    );
}

fn randomize_norm(rng: &mut RomuDuoJrRand, norm: &mut RmsNorm) {
    for w in &mut norm.weight {
        *w = NORM_CENTRE + bf16_exact_signed(rng, NORM_AMPLITUDE);
    }
}

fn randomize_vec(rng: &mut RomuDuoJrRand, values: &mut [f32], amp: f32) {
    for v in values {
        *v = bf16_exact_signed(rng, amp);
    }
}

fn randomize_triple(
    rng: &mut RomuDuoJrRand,
    a: &mut QuantLinear,
    b: &mut QuantLinear,
    c: &mut QuantLinear,
) {
    randomize_linear(rng, a);
    randomize_linear(rng, b);
    randomize_linear(rng, c);
}

fn randomize_batching_surface(rng: &mut RomuDuoJrRand, model: &mut Model) {
    randomize_linear(rng, &mut model.word_embeddings);
    randomize_linear(rng, &mut model.lm_head);
    randomize_norm(rng, &mut model.norm);
    for layer in &mut model.layers {
        randomize_norm(rng, &mut layer.input_layernorm);
        randomize_norm(rng, &mut layer.post_attention_layernorm);
        match &mut layer.mlp {
            MlpModule::Dense(d) => {
                randomize_triple(rng, &mut d.gate_proj, &mut d.up_proj, &mut d.down_proj);
            }
            MlpModule::Moe(moe) => {
                let moe = &mut **moe;
                randomize_vec(rng, &mut moe.gate_weight, ROUTER_AMPLITUDE);
                randomize_vec(rng, &mut moe.expert_bias, ROUTER_BIAS_AMPLITUDE);
                randomize_triple(
                    rng,
                    &mut moe.shared_up_proj,
                    &mut moe.shared_gate_proj,
                    &mut moe.shared_down_proj,
                );
                for e in &mut moe.experts {
                    randomize_triple(rng, &mut e.up_proj, &mut e.gate_proj, &mut e.down_proj);
                }
            }
        }
    }
}

fn seeded_model() -> flm_common::Result<(ModelConfig, Model)> {
    let spec = TinyModelSpec::default();
    let config = ModelConfig::from_json_str(&spec.config_json_string())?;
    let device: Arc<dyn gpu_compute::ComputeDevice> = Arc::new(flm_ops::CpuDevice::new());
    let mut model = Model::zeros(device, &config);
    randomize_batching_surface(&mut RomuDuoJrRand::with_seed(PARITY_SEED), &mut model);
    Ok((config, model))
}

fn prefill_logits(
    model: &Model,
    config: &ModelConfig,
    tokens: &[u32],
    chunk: usize,
) -> flm_common::Result<Vec<f32>> {
    let mut state = SessionState::from_config(config);
    state.force_cpu = true;
    let mut logits = vec![0.0f32; config.vocab_size];
    ChunkedPrefill::new(PrefillChunkSize::new(chunk)?).run(
        model,
        tokens,
        &mut state,
        &mut logits,
    )?;
    assert_eq!(
        (state.step, state.token_history.as_slice()),
        (tokens.len(), tokens)
    );
    Ok(logits)
}

fn relative_l2(a: &[f32], b: &[f32]) -> f32 {
    let diff: f32 = a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum();
    let norm: f32 = b.iter().map(|y| y.powi(2)).sum();
    diff.sqrt() / if norm > 0.0 { norm.sqrt() } else { 1.0 }
}

fn argmax(logits: &[f32]) -> usize {
    logits
        .iter()
        .enumerate()
        .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &v)| {
            if v > bv { (i, v) } else { (bi, bv) }
        })
        .0
}

#[test]
fn test_batched_prefill_matches_sequential_and_argmax() -> flm_common::Result<()> {
    let (config, model) = seeded_model()?;
    let tokens: Vec<u32> = (0..PROMPT_LEN)
        .map(|i| {
            u32::try_from(i * 7 % config.vocab_size)
                .map_err(|e| flm_common::Error::InvalidShape(e.to_string()))
        })
        .collect::<flm_common::Result<Vec<u32>>>()?;
    let sequential = prefill_logits(&model, &config, &tokens, 1)?;
    let energy: f64 = sequential.iter().map(|v| f64::from(*v).abs()).sum();
    assert!(energy > 0.0 && sequential.iter().all(|v| v.is_finite()));
    let expected = argmax(&sequential);
    for chunk in [2usize, 3, 5, 7, PROMPT_LEN, PROMPT_LEN * 2] {
        let batched = prefill_logits(&model, &config, &tokens, chunk)?;
        assert!(relative_l2(&batched, &sequential) < BATCH_PARITY_TOLERANCE);
        assert_eq!(argmax(&batched), expected, "chunk={chunk} moved argmax");
    }
    assert!(matches!(
        PrefillChunkSize::new(0),
        Err(flm_common::Error::Config(_))
    ));
    Ok(())
}

#[test]
fn test_lfm3_short_conv_runtime_extension_chunked_and_intermediate_prefill()
-> flm_common::Result<()> {
    const CONV_KERNEL: usize = 7;
    const INTERMEDIATE_PREFIX_LEN: usize = 5;
    let (mut config, mut model) = seeded_model()?;
    let hidden = config.hidden_size;
    let mut rng = RomuDuoJrRand::with_seed(PARITY_SEED ^ 0x4C46_4D33);
    let mut in_proj = QuantLinear::zeros(hidden, hidden.saturating_mul(3));
    let mut out_proj = QuantLinear::zeros(hidden, hidden);
    randomize_linear(&mut rng, &mut in_proj);
    randomize_linear(&mut rng, &mut out_proj);
    let mut conv_weight = vec![0.0f32; hidden.saturating_mul(CONV_KERNEL)];
    randomize_vec(&mut rng, &mut conv_weight, SCALE_AMPLITUDE);

    // Replace layer 0 with LFM3's placeholder Mamba2 (empty `in_proj`) + `Lfm3ShortConvWeights`,
    // which previously triggered `Mamba2 x_conv 1x OOB` when `ChunkedPrefill` bypassed
    // `Model::forward_batch` on `has_runtime_extensions()` models and verifies lazy `conv_state`
    // resizing from `SessionState::from_config`.
    model.layers[0].attention = flm_model::model::AttentionModule::Mamba2(Box::new(
        flm_model::modules::Mamba2LayerWeights {
            num_heads: 1,
            head_dim: hidden,
            d_state: 1,
            conv_kernel: CONV_KERNEL,
            in_proj: Vec::new(),
            conv1d: Vec::new(),
            dt_proj: Vec::new(),
            dt_bias: Vec::new(),
            a_log: Vec::new(),
            d_skip: Vec::new(),
            out_proj: Vec::new(),
        },
    ));
    let mut spec = config.to_spec();
    spec.layers[0].attention = flm_common::AttentionKind::Mamba2;
    config = ModelConfig::from_spec(&spec);
    model.config = config.clone();
    let mut arch_ext = flm_model::model::ArchRuntimeExt::empty(model.layers.len());
    arch_ext.short_conv_layers[0] = Some(flm_model::model::Lfm3ShortConvWeights {
        in_proj,
        conv_weight,
        conv_bias: None,
        out_proj,
        conv_kernel: CONV_KERNEL,
        hidden_size: hidden,
    });
    model.arch_ext = Some(Arc::new(arch_ext));
    assert!(model.has_runtime_extensions());

    let tokens: Vec<u32> = (0..PROMPT_LEN)
        .map(|i| {
            u32::try_from((i * 5 + 1) % config.vocab_size)
                .map_err(|e| flm_common::Error::InvalidShape(e.to_string()))
        })
        .collect::<flm_common::Result<Vec<u32>>>()?;

    let mut ref_state = model.create_state();
    let mut ref_logits = vec![0.0f32; config.vocab_size];
    model.forward(&tokens, &mut ref_state, &mut ref_logits)?;

    let chunked_logits = prefill_logits(&model, &config, &tokens, 4)?;
    assert!(relative_l2(&chunked_logits, &ref_logits) < BATCH_PARITY_TOLERANCE);
    assert_eq!(argmax(&chunked_logits), argmax(&ref_logits));

    let mut split_state = SessionState::from_config(&config);
    let mut split_logits = vec![0.0f32; config.vocab_size];
    let chunk_sz = Some(PrefillChunkSize::new(3)?);
    crate::prefill_intermediate_chunk(
        &model,
        &tokens[..INTERMEDIATE_PREFIX_LEN],
        &mut split_state,
        chunk_sz,
    )?;
    crate::prefill(
        &model,
        &tokens[INTERMEDIATE_PREFIX_LEN..],
        &mut split_state,
        chunk_sz,
        &mut split_logits,
    )?;
    assert_eq!(split_state.step, PROMPT_LEN);
    assert!(relative_l2(&split_logits, &ref_logits) < BATCH_PARITY_TOLERANCE);
    assert_eq!(argmax(&split_logits), argmax(&ref_logits));
    Ok(())
}

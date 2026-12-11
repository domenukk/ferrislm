// verification-level: V5
//! `L153.E.3` — Parallel static upload with GPU/SIMD scale widening verification.
//!
//! Verifies that:
//! 1. Multi-expert layers uploaded via the parallel static upload path (`upload_stacked_experts_parallel`
//!    / `DeviceQuantWeights::upload_stacked`) produce device buffers (`w_q`, `scales`, `biases`)
//!    that are byte-identical to the legacy serial reference path (`upload_stacked_experts_serial_reference`).
//! 2. The legacy serial CPU scale conversion path (`convert_bf16_scales_to_f32_serial_cpu`) has `0`
//!    production callers during `DeviceQuantWeights::upload` and `DeviceQuantWeights::upload_stacked`.
#![cfg(test)]

use std::sync::Mutex;

use flm_common::LayerIdx;
use flm_model::{
    constants::NIBBLES_PER_U32,
    model::graph_weights::{
        DeviceQuantWeights, TensorRole, WeightRef,
        parallel_static_upload_cpu_scale_conversion_call_count,
        reset_parallel_static_upload_cpu_scale_conversion_call_count,
        upload_stacked_experts_parallel, upload_stacked_experts_serial_reference,
    },
    modules::linear::QuantLinear,
};
use gpu_compute::vulkan::Context;
use half::bf16;

const TEST_IN_FEATURES: usize = 128;
const TEST_OUT_FEATURES: usize = 16;
const TEST_GROUP_SIZE: usize = 64;
const TEST_NUM_EXPERTS: usize = 8;
const TEST_NUM_LAYERS: usize = 2;
const WORD_PRIME_MULT: u32 = 0x9E37_79B9;
const SCALE_BASE: f32 = 0.031_25;
const SCALE_STEP: f32 = 0.007_812_5;
const BIAS_BASE: f32 = -0.125;
const BIAS_STEP: f32 = 0.015_625;

static SERIAL_COUNTER_LOCK: Mutex<()> = Mutex::new(());

fn build_deterministic_expert(
    layer_idx: usize,
    expert_idx: usize,
) -> flm_common::Result<QuantLinear> {
    let words_per_expert = TEST_OUT_FEATURES * TEST_IN_FEATURES.div_euclid(NIBBLES_PER_U32);
    let groups_per_expert = TEST_OUT_FEATURES * TEST_IN_FEATURES.div_euclid(TEST_GROUP_SIZE);
    let seed_base = u32::try_from(layer_idx * 1000 + expert_idx * 37 + 1)
        .map_err(|e| flm_common::Error::Config(format!("seed conversion failed: {e}")))?;

    let mut w_q = Vec::with_capacity(words_per_expert);
    for word_idx in 0..words_per_expert {
        let word_u32 = u32::try_from(word_idx)
            .map_err(|e| flm_common::Error::Config(format!("word_idx conversion failed: {e}")))?;
        w_q.push(
            seed_base
                .wrapping_add(word_u32)
                .wrapping_mul(WORD_PRIME_MULT),
        );
    }

    let mut scales = Vec::with_capacity(groups_per_expert);
    let mut biases = Vec::with_capacity(groups_per_expert);
    for group_idx in 0..groups_per_expert {
        let pattern = match u16::try_from((layer_idx + expert_idx + group_idx) % 17).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        };
        let factor = f32::from(pattern);
        scales.push(bf16::from_f32(SCALE_BASE + factor * SCALE_STEP));
        biases.push(bf16::from_f32(BIAS_BASE + factor * BIAS_STEP));
    }

    Ok(QuantLinear::new(
        TEST_IN_FEATURES,
        TEST_OUT_FEATURES,
        TEST_GROUP_SIZE,
        w_q,
        scales,
        biases,
    ))
}

fn verify_layer_byte_parity(
    ctx: &Context,
    layer_idx: usize,
    experts: &[QuantLinear],
) -> flm_common::Result<()> {
    let expert_refs: Vec<&QuantLinear> = experts.iter().collect();
    let layer = LayerIdx::new(layer_idx);
    let what = WeightRef::layer(layer, TensorRole::MoeExpertsGateProj);

    let parallel = upload_stacked_experts_parallel(ctx, &expert_refs, what)?;
    let serial = upload_stacked_experts_serial_reference(ctx, &expert_refs, what)?;

    let mut parallel_wq = vec![0u32; parallel.w_q.len()];
    let mut serial_wq = vec![0u32; serial.w_q.len()];
    parallel
        .w_q
        .read_into(&mut parallel_wq)
        .map_err(|e| flm_common::Error::Compute(format!("parallel w_q read failed: {e}")))?;
    serial
        .w_q
        .read_into(&mut serial_wq)
        .map_err(|e| flm_common::Error::Compute(format!("serial w_q read failed: {e}")))?;
    if bytemuck::cast_slice::<u32, u8>(&parallel_wq) != bytemuck::cast_slice::<u32, u8>(&serial_wq)
    {
        return Err(flm_common::Error::Tensor(format!(
            "layer {layer_idx} w_q byte mismatch between parallel and serial upload"
        )));
    }

    let (Some(par_psb), Some(ser_psb)) = (parallel.packed_sb(), serial.packed_sb()) else {
        return Err(flm_common::Error::Tensor(
            "expected PackedBf16x2 on Vulkan stacked expert upload".to_owned(),
        ));
    };
    let mut parallel_sb = vec![0u32; par_psb.len()];
    let mut serial_sb = vec![0u32; ser_psb.len()];
    par_psb
        .read_into(&mut parallel_sb)
        .map_err(|e| flm_common::Error::Compute(format!("parallel packed_sb read failed: {e}")))?;
    ser_psb
        .read_into(&mut serial_sb)
        .map_err(|e| flm_common::Error::Compute(format!("serial packed_sb read failed: {e}")))?;
    if bytemuck::cast_slice::<u32, u8>(&parallel_sb) != bytemuck::cast_slice::<u32, u8>(&serial_sb)
    {
        return Err(flm_common::Error::Tensor(format!(
            "layer {layer_idx} packed_sb byte mismatch between parallel and serial upload"
        )));
    }

    Ok(())
}

#[test]
fn test_l153_parallel_static_upload_byte_parity_and_zero_serial_cpu_callers()
-> flm_common::Result<()> {
    let guard = SERIAL_COUNTER_LOCK
        .lock()
        .map_err(|e| flm_common::Error::Compute(format!("counter mutex poisoned: {e}")))?;
    let ctx = Context::new()
        .map_err(|e| flm_common::Error::Compute(format!("Vulkan Context init failed: {e}")))?;

    reset_parallel_static_upload_cpu_scale_conversion_call_count();

    let mut all_layers = Vec::with_capacity(TEST_NUM_LAYERS);
    for layer_idx in 0..TEST_NUM_LAYERS {
        let mut layer_experts = Vec::with_capacity(TEST_NUM_EXPERTS);
        for expert_idx in 0..TEST_NUM_EXPERTS {
            layer_experts.push(build_deterministic_expert(layer_idx, expert_idx)?);
        }
        all_layers.push(layer_experts);
    }

    for (layer_idx, layer_experts) in all_layers.iter().enumerate() {
        let refs: Vec<&QuantLinear> = layer_experts.iter().collect();
        let layer = LayerIdx::new(layer_idx);
        let stacked = DeviceQuantWeights::upload_stacked(
            &ctx,
            &refs,
            WeightRef::layer(layer, TensorRole::MoeExpertsGateProj),
        )?;
        assert!(stacked.device_bytes() > 0);
        let first_expert = layer_experts
            .first()
            .ok_or_else(|| flm_common::Error::Config("empty layer_experts".to_owned()))?;
        let single = DeviceQuantWeights::upload(
            &ctx,
            first_expert,
            WeightRef::layer(layer, TensorRole::MoeSharedGateProj),
        )?;
        assert!(single.device_bytes() > 0);
    }

    assert_eq!(
        parallel_static_upload_cpu_scale_conversion_call_count(),
        0,
        "production static upload must not invoke legacy serial CPU bf16->f32 scale conversion"
    );

    for (layer_idx, layer_experts) in all_layers.iter().enumerate() {
        verify_layer_byte_parity(&ctx, layer_idx, layer_experts)?;
    }

    assert!(
        parallel_static_upload_cpu_scale_conversion_call_count() > 0,
        "serial reference upload must increment the legacy CPU scale conversion counter"
    );
    drop(guard);
    Ok(())
}

// verification-level: V5
//! Acceptance test for `L103.D.1`: Layer-0 Residual-Gate Lookahead Cascade &
//! Entropy-Weighted Slot Partitioning (`ResidualGateCascade` & `plan_layer_partitions_with_entropy_weights`).
#![cfg(test)]

use flm_common::{Error, Result};
use flm_model::modules::prerouter::{
    CASCADE_DEFAULT_HIDDEN_DIM, CASCADE_DEFAULT_NUM_EXPERTS, CASCADE_END_LAYER,
    CASCADE_M_EARLY_TOP_K, CASCADE_NUM_LAYERS, CASCADE_START_LAYER, CASCADE_TOTAL_WEIGHT_BYTES,
    DEFAULT_CASCADE_RMS_EPS, DEFAULT_TOTAL_MOE_LAYERS, ResidualGateCascade,
    ResidualGateLayerWeights, compute_entropy_weighted_slot_quotas,
};
use flm_stream::residency_partition::{
    EDGE0_8B_ENTROPY_WEIGHTS, HEADLESS_EARLY_LAYER_ENTROPY_WEIGHT,
    PREROUTER_COVERED_LAYER_ENTROPY_WEIGHT, plan_layer_partitions,
    plan_layer_partitions_with_entropy_weights,
};

fn build_synthetic_cascade() -> Result<ResidualGateCascade> {
    let mut layers = Vec::with_capacity(CASCADE_NUM_LAYERS);
    for layer_idx in CASCADE_START_LAYER..=CASCADE_END_LAYER {
        let rms_norm_weight = vec![1.0_f32; CASCADE_DEFAULT_HIDDEN_DIM];
        let mut gate_f32 = vec![0.0_f32; CASCADE_DEFAULT_NUM_EXPERTS * CASCADE_DEFAULT_HIDDEN_DIM];
        for e in 0..CASCADE_DEFAULT_NUM_EXPERTS {
            let rank_boost = if (0..CASCADE_M_EARLY_TOP_K)
                .any(|k| (layer_idx * 5 + k) % CASCADE_DEFAULT_NUM_EXPERTS == e)
            {
                0.08_f32
            } else {
                -0.02_f32
            };
            for d in 0..CASCADE_DEFAULT_HIDDEN_DIM {
                if let Some(slot) = gate_f32.get_mut(e * CASCADE_DEFAULT_HIDDEN_DIM + d) {
                    *slot = rank_boost;
                }
            }
        }
        layers.push(ResidualGateLayerWeights::from_f32(
            layer_idx,
            rms_norm_weight,
            &gate_f32,
            CASCADE_DEFAULT_NUM_EXPERTS,
            CASCADE_DEFAULT_HIDDEN_DIM,
        )?);
    }
    ResidualGateCascade::new(
        layers,
        CASCADE_DEFAULT_NUM_EXPERTS,
        CASCADE_DEFAULT_HIDDEN_DIM,
        CASCADE_M_EARLY_TOP_K,
        DEFAULT_CASCADE_RMS_EPS,
    )
}

#[test]
fn test_layer0_residual_gate_cascade_and_entropy_weighted_partitions() -> Result<()> {
    let cascade = build_synthetic_cascade()?;
    assert_eq!(cascade.layers.len(), 7);
    assert_eq!(
        cascade.total_gate_weight_bytes(),
        CASCADE_TOTAL_WEIGHT_BYTES
    );

    let h_0 = vec![0.5_f32; CASCADE_DEFAULT_HIDDEN_DIM];
    let schedule = cascade
        .plan_lookahead_and_quotas(&h_0, 460, DEFAULT_TOTAL_MOE_LAYERS)
        .map_err(|e| Error::InvalidShape(e.to_string()))?;
    assert_eq!(schedule.candidates_by_layer.len(), 7);
    for cand in &schedule.candidates_by_layer {
        assert_eq!(cand.top_candidates.len(), CASCADE_M_EARLY_TOP_K);
    }

    let quotas = compute_entropy_weighted_slot_quotas(460, DEFAULT_TOTAL_MOE_LAYERS)
        .map_err(|e| Error::InvalidShape(e.to_string()))?;
    assert_eq!(quotas.layer_quotas.iter().sum::<usize>(), 460);

    let mut layer_expert_counts = vec![0usize; 24];
    for count in layer_expert_counts.iter_mut().skip(1) {
        *count = 128;
    }

    let partitions = plan_layer_partitions(920, &layer_expert_counts, 0)
        .map_err(|e| Error::InvalidShape(e.to_string()))?;
    let explicit_partitions = plan_layer_partitions_with_entropy_weights(
        920,
        &layer_expert_counts,
        0,
        &EDGE0_8B_ENTROPY_WEIGHTS,
    )
    .map_err(|e| Error::InvalidShape(e.to_string()))?;
    assert_eq!(partitions, explicit_partitions);
    const {
        assert!(HEADLESS_EARLY_LAYER_ENTROPY_WEIGHT > PREROUTER_COVERED_LAYER_ENTROPY_WEIGHT);
    };
    assert!(partitions[1].capacity() > partitions[8].capacity());

    // Live GPU DecodeStateMachine execution with 8 layers (Layer 0 -> L1..3, Layer 3 -> L4..7)
    let ctx: std::sync::Arc<dyn gpu_compute::ComputeDevice> = std::sync::Arc::new(
        gpu_compute::vulkan::Context::new()
            .map_err(|e| Error::Compute(format!("Vulkan Context::new: {e}")))?,
    );
    let spec = flm_testkit::TinyModelSpec {
        num_layers: 8,
        ..Default::default()
    };
    let config = flm_model::ModelConfig::from_json_str(&spec.config_json_string())?;
    let model = flm_engine::state_machine::drivers::build_seeded_random_model(
        std::sync::Arc::clone(&ctx),
        &config,
        0x5EED_CA5C_AD01,
    );
    let dev_cascade =
        flm_engine::prerouter_device::DeviceResidualGateCascade::from_model(&ctx, &model)?
            .ok_or_else(|| {
                Error::InvalidShape(
                    "expected DeviceResidualGateCascade on 8-layer MoE model".to_owned(),
                )
            })?;
    assert_eq!(dev_cascade.cascade.layers.len(), 7);

    let probe_h = vec![0.25_f32; dev_cascade.cascade.hidden_dim];
    let gpu_candidates = dev_cascade.evaluate_slice_on_device(&probe_h)?;
    let cpu_candidates = dev_cascade
        .cascade
        .evaluate_layer0_lookahead(&probe_h)
        .map_err(|e| Error::Compute(format!("cpu evaluate_layer0_lookahead: {e}")))?;
    assert_eq!(gpu_candidates.len(), cpu_candidates.len());
    for (gpu_c, cpu_c) in gpu_candidates.iter().zip(cpu_candidates.iter()) {
        assert_eq!(gpu_c.layer_idx, cpu_c.layer_idx);
        assert_eq!(gpu_c.top_candidates, cpu_c.top_candidates);
        assert_eq!(gpu_c.probabilities.len(), cpu_c.probabilities.len());
        let prob_sum: f32 = gpu_c.probabilities.iter().sum();
        assert!(
            (prob_sum - 1.0).abs() < 1e-3,
            "expected GPU softmax probabilities to sum to ~1.0, got {prob_sum}"
        );
    }

    let mut state = flm_engine::SessionState::from_config(&config);
    let coord =
        flm_stream::PrefetchCoordinator::with_stream_mode(4, flm_stream::StreamMode::SoftMiss)
            .map_err(|e| Error::Compute(format!("with_stream_mode: {e}")))?;
    state.coordinator = Some(coord);
    let mut logits = vec![0.0f32; config.vocab_size];
    let mut sm = flm_engine::DecodeStateMachine::new(&model, 7u32, &mut state, &mut logits)?;
    while sm.step() != flm_engine::DecodeStep::AwaitToken {
        sm.advance_record()?;
    }
    sm.wait_token_sync()?;
    drop(sm);

    let tickets_submitted_layers_1_to_7 = (1..=7)
        .filter(|l| {
            state
                .predicted_experts
                .get(l)
                .is_some_and(|v| !v.is_empty())
        })
        .count();
    assert!(
        tickets_submitted_layers_1_to_7 >= 7,
        "expected tickets_submitted_layers_1_to_7 >= 7 across layers 1..=7, got {tickets_submitted_layers_1_to_7}"
    );
    Ok(())
}

#[test]
fn test_layer0_residual_gate_cascade_wgpu_async() -> Result<()> {
    let ctx: std::sync::Arc<dyn gpu_compute::ComputeDevice> = std::sync::Arc::new(
        gpu_compute::wgpu::WgpuDevice::new()
            .map_err(|e| Error::Compute(format!("WgpuDevice::new: {e}")))?,
    );
    let spec = flm_testkit::TinyModelSpec {
        num_layers: 8,
        ..Default::default()
    };
    let config = flm_model::ModelConfig::from_json_str(&spec.config_json_string())?;
    let model = flm_engine::state_machine::drivers::build_seeded_random_model(
        std::sync::Arc::clone(&ctx),
        &config,
        0x5EED_CA5C_AD01,
    );
    let dev_cascade =
        flm_engine::prerouter_device::DeviceResidualGateCascade::from_model(&ctx, &model)?
            .ok_or_else(|| {
                Error::InvalidShape(
                    "expected DeviceResidualGateCascade on 8-layer WgpuDevice MoE model".to_owned(),
                )
            })?;
    let probe_h = vec![0.25_f32; dev_cascade.cascade.hidden_dim];
    let gpu_candidates = dev_cascade.evaluate_slice_on_device(&probe_h)?;
    let cpu_candidates = dev_cascade
        .cascade
        .evaluate_layer0_lookahead(&probe_h)
        .map_err(|e| Error::Compute(format!("cpu evaluate_layer0_lookahead: {e}")))?;
    for (gpu_c, cpu_c) in gpu_candidates.iter().zip(cpu_candidates.iter()) {
        assert_eq!(gpu_c.layer_idx, cpu_c.layer_idx);
        assert_eq!(gpu_c.top_candidates, cpu_c.top_candidates);
    }

    let mut state = flm_engine::SessionState::from_config(&config);
    let coord =
        flm_stream::PrefetchCoordinator::with_stream_mode(4, flm_stream::StreamMode::SoftMiss)
            .map_err(|e| Error::Compute(format!("with_stream_mode: {e}")))?;
    state.coordinator = Some(coord);
    let mut logits = vec![0.0f32; config.vocab_size];
    let waiter = flm_engine::NativePollCompletion::new();
    for tok in [7u32, 9u32] {
        let mut sm = flm_engine::DecodeStateMachine::new(&model, tok, &mut state, &mut logits)?;
        while sm.step() != flm_engine::DecodeStep::AwaitToken {
            sm.advance_record()?;
        }
        futures::executor::block_on(sm.wait_token_async(&waiter))?;
        drop(sm);
        let tickets_submitted_layers_1_to_7 = (1..=7)
            .filter(|l| {
                state
                    .predicted_experts
                    .get(l)
                    .is_some_and(|v| !v.is_empty())
            })
            .count();
        assert_eq!(
            tickets_submitted_layers_1_to_7, 7,
            "expected all 7 cascade layers to have GPU-staged predictions on WgpuDevice async path"
        );
    }
    Ok(())
}

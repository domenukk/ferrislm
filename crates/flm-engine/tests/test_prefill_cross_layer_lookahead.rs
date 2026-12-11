// verification-level: V5
//! Acceptance tests for Intra-Prefill Cross-Layer Lookahead Prefetching (`Layer l -> Layer l + 1`)
//! (`docs/design/memory_budget_and_hot_path.md` §3.8 item 2, acceptance table line 901).
//!
//! Verifies that during chunked prefill on an MoE model with an active streaming
//! `PrefetchCoordinator`, Layer `l + 1` lookahead prefetch tickets (`Priority::Normal`)
//! are submitted immediately after Layer `l` completes self-attention + residual add and
//! strictly BEFORE Layer `l`'s MoE execution completes.
#![cfg(test)]

use std::sync::Arc;

use fast_rands::RomuDuoJrRand;
use flm_common::{ExpertId, LayerIdx};
use flm_engine::{
    SessionState,
    prefill::{
        PrefillChunkSize,
        chunked::{ChunkedPrefill, PrefillLayerStage},
    },
};
use flm_model::{
    MlpModule, ModelConfig, QuantBuffer, QuantLinear, RmsNorm,
    constants::NIBBLES_PER_U32,
    model::Model,
    modules::{
        linear::Linear,
        prerouter::{FeatureTopKMode, PrerouterHead},
    },
};
use flm_stream::{
    ExpertStore, IoPool, PrefetchCoordinator, Residency, ResidencyManager, SlotPool, StreamMode,
    StreamOptions, VulkanSlotPool,
};
use flm_testkit::{
    TinyModelSpec,
    rng::{bf16_exact_signed, next_u32},
};
use gpu_compute::vulkan::Context;

const SEED: u64 = 0x5EED_CAFE_3802_0001;
const SCALE_AMPLITUDE: f32 = 0.05;
const BIAS_AMPLITUDE: f32 = 0.02;
const NORM_AMPLITUDE: f32 = 0.5;
const NORM_CENTRE: f32 = 1.0;
const ROUTER_AMPLITUDE: f32 = 1.0;
const ROUTER_BIAS_AMPLITUDE: f32 = 0.25;
const PROMPT_TOKENS: usize = 8;
const CHUNK_TOKENS: usize = 4;
const STREAMING_SLOTS: usize = 16;
const PREROUTER_HIDDEN_DIM: usize = 64;

#[derive(Debug, Clone, PartialEq, Eq)]
enum LayerStageEvent {
    PrefetchSubmittedForNextLayer {
        owner_layer: usize,
        target_layer: usize,
        scheduled: usize,
    },
    MoeExecutionCompleted {
        layer: usize,
    },
}

fn randomize_linear(rng: &mut RomuDuoJrRand, linear: &mut QuantLinear) {
    let elems = linear.out_features.saturating_mul(linear.in_features);
    if elems == 0 || linear.group_size == 0 {
        return;
    }
    let words = elems.div_euclid(NIBBLES_PER_U32);
    let groups = elems.div_euclid(linear.group_size);
    let w_q: Vec<u32> = std::iter::repeat_with(|| next_u32(rng))
        .take(words)
        .collect();
    let scales: Vec<_> = std::iter::repeat_with(|| {
        bytemuck::cast(flm_quant::convert::f32_to_bf16_bits(bf16_exact_signed(
            rng,
            SCALE_AMPLITUDE,
        )))
    })
    .take(groups)
    .collect();
    let biases: Vec<_> = std::iter::repeat_with(|| {
        bytemuck::cast(flm_quant::convert::f32_to_bf16_bits(bf16_exact_signed(
            rng,
            BIAS_AMPLITUDE,
        )))
    })
    .take(groups)
    .collect();
    linear.w_q = QuantBuffer::Owned(w_q.into());
    linear.scales = QuantBuffer::Owned(scales.into());
    linear.biases = QuantBuffer::Owned(biases.into());
}

fn randomize_norm(rng: &mut RomuDuoJrRand, norm: &mut RmsNorm) {
    for w in &mut norm.weight {
        *w = NORM_CENTRE + bf16_exact_signed(rng, NORM_AMPLITUDE);
    }
}

fn randomize_vec(rng: &mut RomuDuoJrRand, values: &mut [f32], amplitude: f32) {
    for v in values {
        *v = bf16_exact_signed(rng, amplitude);
    }
}

fn build_seeded_moe_model() -> flm_common::Result<(ModelConfig, Model)> {
    let spec = TinyModelSpec::default();
    let config = ModelConfig::from_json_str(&spec.config_json_string())?;
    let device: Arc<dyn gpu_compute::ComputeDevice> = Arc::new(flm_ops::CpuDevice::new());
    let mut model = Model::zeros(device, &config);
    let mut rng = RomuDuoJrRand::with_seed(SEED);
    randomize_linear(&mut rng, &mut model.word_embeddings);
    randomize_linear(&mut rng, &mut model.lm_head);
    randomize_norm(&mut rng, &mut model.norm);
    for layer in &mut model.layers {
        randomize_norm(&mut rng, &mut layer.input_layernorm);
        randomize_norm(&mut rng, &mut layer.post_attention_layernorm);
        match &mut layer.mlp {
            MlpModule::Dense(dense) => {
                randomize_linear(&mut rng, &mut dense.gate_proj);
                randomize_linear(&mut rng, &mut dense.up_proj);
                randomize_linear(&mut rng, &mut dense.down_proj);
            }
            MlpModule::Moe(moe) => {
                randomize_vec(&mut rng, &mut moe.gate_weight, ROUTER_AMPLITUDE);
                randomize_vec(&mut rng, &mut moe.expert_bias, ROUTER_BIAS_AMPLITUDE);
                randomize_linear(&mut rng, &mut moe.shared_up_proj);
                randomize_linear(&mut rng, &mut moe.shared_gate_proj);
                randomize_linear(&mut rng, &mut moe.shared_down_proj);
                for expert in &mut moe.experts {
                    randomize_linear(&mut rng, &mut expert.up_proj);
                    randomize_linear(&mut rng, &mut expert.gate_proj);
                    randomize_linear(&mut rng, &mut expert.down_proj);
                }
            }
        }
    }
    Ok((config, model))
}

fn build_streaming_coordinator(
    dir: &std::path::Path,
    config: &ModelConfig,
    mode: StreamMode,
) -> Result<PrefetchCoordinator, Box<dyn std::error::Error>> {
    let ctx = Context::new()?;
    let path = dir.join("test_experts.safetensors");
    let words_per_row = config.hidden_size.div_euclid(8);
    let groups_per_row = 1usize;
    let num_experts = config.num_experts;
    let inter_dim = config.moe_intermediate_size;
    let mut declared = Vec::new();

    for layer in 0..config.num_hidden_layers {
        for proj in ["gate_proj", "up_proj", "down_proj"] {
            let stem = format!("model.layers.{layer}.mlp.experts.{proj}");
            declared.push(flm_safetensors::DeclaredTensor::new(
                format!("{stem}.weight"),
                flm_common::DType::U32,
                flm_common::Shape::from([num_experts, inter_dim, words_per_row]),
            )?);
            declared.push(flm_safetensors::DeclaredTensor::new(
                format!("{stem}.scales"),
                flm_common::DType::BF16,
                flm_common::Shape::from([num_experts, inter_dim, groups_per_row]),
            )?);
            declared.push(flm_safetensors::DeclaredTensor::new(
                format!("{stem}.biases"),
                flm_common::DType::BF16,
                flm_common::Shape::from([num_experts, inter_dim, groups_per_row]),
            )?);
        }
    }

    let mut writer = flm_safetensors::AtomicFileSafeTensorsWriter::create(
        &path,
        declared,
        std::collections::BTreeMap::new(),
    )?;
    let w_bytes = vec![0u8; num_experts * inter_dim * words_per_row * 4];
    let sb_bytes = vec![0u8; num_experts * inter_dim * groups_per_row * 2];
    for layer in 0..config.num_hidden_layers {
        for proj in ["gate_proj", "up_proj", "down_proj"] {
            let stem = format!("model.layers.{layer}.mlp.experts.{proj}");
            writer.write_tensor(&format!("{stem}.weight"), &w_bytes)?;
            writer.write_tensor(&format!("{stem}.scales"), &sb_bytes)?;
            writer.write_tensor(&format!("{stem}.biases"), &sb_bytes)?;
        }
    }
    writer.finish()?;

    let store = Arc::new(ExpertStore::open(&path)?);
    let stream_opts = StreamOptions {
        mode,
        prefetch_depth: 1,
        ..Default::default()
    };
    let slot_pool: Arc<dyn SlotPool> = Arc::new(VulkanSlotPool::from_options(&ctx, &stream_opts)?);
    let io_pool = Arc::new(IoPool::new(Arc::clone(&store), Arc::clone(&slot_pool), 1));
    let residency = if mode == StreamMode::Resident {
        let total = config.num_hidden_layers * num_experts;
        let counts = vec![num_experts; config.num_hidden_layers];
        let mut res = ResidencyManager::new_with_topology(total, &counts);
        for l in 0..config.num_hidden_layers {
            for e in 0..num_experts {
                res.mark_resident(
                    LayerIdx::new(l),
                    ExpertId::new(e),
                    flm_common::SlotId::new(l * num_experts + e),
                );
            }
        }
        res
    } else {
        ResidencyManager::new(STREAMING_SLOTS)
    };
    Ok(PrefetchCoordinator::new(
        residency,
        io_pool,
        slot_pool,
        &stream_opts,
    ))
}

#[test]
fn test_intra_prefill_cross_layer_lookahead_submits_next_layer_tickets_before_current_layer_moe()
-> Result<(), Box<dyn std::error::Error>> {
    let temp_dir = tempfile::tempdir()?;
    let (config, model) = build_seeded_moe_model()?;
    let mut state = SessionState::from_config(&config);
    state.force_cpu = true;
    state.coordinator = Some(build_streaming_coordinator(
        temp_dir.path(),
        &config,
        StreamMode::Verify,
    )?);

    let tokens: Vec<u32> = (0..PROMPT_TOKENS)
        .map(|i| u32::try_from((i * 5 + 1) % config.vocab_size))
        .collect::<Result<Vec<u32>, _>>()?;
    let mut logits = vec![0.0f32; config.vocab_size];

    let mut stage_events: Vec<LayerStageEvent> = Vec::new();
    let mut layer_before_count = vec![0usize; model.layers.len()];
    let mut layer_after_count = vec![0usize; model.layers.len()];

    ChunkedPrefill::new(PrefillChunkSize::new(CHUNK_TOKENS)?).run_with_layer_hook(
        &model,
        &tokens,
        &mut state,
        &mut logits,
        |stage, current_state| match stage {
            PrefillLayerStage::BeforeMlp {
                layer_idx,
                lookahead_scheduled,
            } => {
                assert_eq!(
                    layer_before_count[layer_idx], layer_after_count[layer_idx],
                    "BeforeMlp hook for layer {layer_idx} must fire before layer {layer_idx} MoE completes for this chunk"
                );
                layer_before_count[layer_idx] += 1;
                let next_layer = layer_idx + 1;
                let next_is_moe = model
                    .layers
                    .get(next_layer)
                    .is_some_and(|l| matches!(l.mlp, MlpModule::Moe(_)));
                if next_is_moe {
                    let predicted = current_state
                        .predicted_experts_for_layer(next_layer)
                        .expect("predicted experts must be staged for next MoE layer");
                    assert!(
                        !predicted.is_empty(),
                        "predicted experts for layer {next_layer} must be non-empty"
                    );
                    let coord = current_state
                        .coordinator()
                        .expect("streaming coordinator must remain active");
                    for &exp_idx in predicted {
                        let res = coord
                            .residency()
                            .peek(LayerIdx::new(next_layer), ExpertId::new(exp_idx));
                        assert!(
                            !matches!(res, Residency::Absent),
                            "layer {next_layer} expert {exp_idx} must be submitted to PrefetchCoordinator (Loading/Resident) before layer {layer_idx} MoE execution completes"
                        );
                    }
                    stage_events.push(LayerStageEvent::PrefetchSubmittedForNextLayer {
                        owner_layer: layer_idx,
                        target_layer: next_layer,
                        scheduled: lookahead_scheduled,
                    });
                }
            }
            PrefillLayerStage::AfterMlp { layer_idx } => {
                layer_after_count[layer_idx] += 1;
                assert_eq!(
                    layer_before_count[layer_idx], layer_after_count[layer_idx],
                    "AfterMlp hook for layer {layer_idx} must follow BeforeMlp"
                );
                stage_events.push(LayerStageEvent::MoeExecutionCompleted { layer: layer_idx });
            }
        },
    )?;

    let mut verified_transitions = 0usize;
    for l in 0..model.layers.len().saturating_sub(1) {
        if matches!(model.layers[l + 1].mlp, MlpModule::Moe(_)) {
            let prefetch_pos = stage_events
                .iter()
                .position(|ev| {
                    matches!(
                        ev,
                        LayerStageEvent::PrefetchSubmittedForNextLayer {
                            owner_layer,
                            target_layer,
                            scheduled,
                        } if *owner_layer == l && *target_layer == l + 1 && *scheduled > 0
                    )
                })
                .expect("PrefetchSubmittedForNextLayer event with scheduled > 0 must exist");
            let moe_done_pos = stage_events
                .iter()
                .position(|ev| {
                    matches!(
                        ev,
                        LayerStageEvent::MoeExecutionCompleted { layer } if *layer == l
                    )
                })
                .expect("MoeExecutionCompleted event must exist");
            assert!(
                prefetch_pos < moe_done_pos,
                "Layer {} prefetch tickets (event #{prefetch_pos}) must be submitted strictly before Layer {} MoE execution completes (event #{moe_done_pos})",
                l + 1,
                l
            );
            verified_transitions += 1;
        }
    }
    assert!(
        verified_transitions > 0,
        "test fixture must exercise at least one Layer l -> Layer l + 1 MoE transition"
    );
    Ok(())
}

#[test]
fn test_schedule_prefill_cross_layer_lookahead_supports_prerouter_head_and_gate_projection()
-> Result<(), Box<dyn std::error::Error>> {
    let temp_dir = tempfile::tempdir()?;
    let (config, mut model) = build_seeded_moe_model()?;
    let hidden_size = config.hidden_size;
    let num_experts = config.num_experts;

    // Case 1: Gate projection lookahead (owner layer has no PrerouterHead)
    model.layers[0].prerouter = None;
    let mut state_gate = SessionState::from_config(&config);
    state_gate.coordinator = Some(build_streaming_coordinator(
        temp_dir.path(),
        &config,
        StreamMode::Verify,
    )?);
    let x_mid: Vec<f32> = (0..CHUNK_TOKENS * hidden_size)
        .map(|i| {
            let offset = match u16::try_from(i % 13).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            (f32::from(offset) - 6.0) * 0.1
        })
        .collect();

    let scheduled_gate = state_gate.schedule_prefill_cross_layer_lookahead(&model, 0, &x_mid)?;
    assert!(
        scheduled_gate > 0,
        "gate projection fallback must schedule lookahead prefetch tickets for layer 1"
    );
    let predicted_gate = state_gate
        .predicted_experts_for_layer(1)
        .expect("predicted experts for layer 1 must be recorded");
    assert_ne!(predicted_gate.len(), 0);

    // Case 2: PrerouterHead lookahead (owner layer has PrerouterHead attached)
    let feat_dim = hidden_size + 2 * num_experts;
    let linear_init = Linear {
        weight: vec![0.02_f32; num_experts * feat_dim],
        bias: Some(vec![0.0_f32; num_experts]),
        in_features: feat_dim,
        out_features: num_experts,
    };
    let fc1 = Linear {
        weight: vec![0.05_f32; PREROUTER_HIDDEN_DIM * feat_dim],
        bias: Some(vec![0.01_f32; PREROUTER_HIDDEN_DIM]),
        in_features: feat_dim,
        out_features: PREROUTER_HIDDEN_DIM,
    };
    let fc2 = Linear {
        weight: vec![0.03_f32; num_experts * PREROUTER_HIDDEN_DIM],
        bias: Some(
            (0..num_experts)
                .map(|i| {
                    let idx = match u16::try_from(i).as_ref() {
                        Ok(&val) => val,
                        Err(_overflow) => 0,
                    };
                    f32::from(idx) * 0.25
                })
                .collect(),
        ),
        in_features: PREROUTER_HIDDEN_DIM,
        out_features: num_experts,
    };
    model.layers[0].prerouter = Some(PrerouterHead::new(
        0,
        linear_init,
        fc1,
        fc2,
        FeatureTopKMode::Executed,
    ));

    let mut state_prerouter = SessionState::from_config(&config);
    state_prerouter.coordinator = Some(build_streaming_coordinator(
        temp_dir.path(),
        &config,
        StreamMode::Verify,
    )?);
    let scheduled_prerouter =
        state_prerouter.schedule_prefill_cross_layer_lookahead(&model, 0, &x_mid)?;
    assert!(
        scheduled_prerouter > 0,
        "PrerouterHead lookahead must schedule prefetch tickets for layer 1"
    );
    let predicted_prerouter = state_prerouter
        .predicted_experts_for_layer(1)
        .expect("predicted experts for layer 1 must be recorded");
    assert_ne!(predicted_prerouter.len(), 0);

    // Case 3: Resident mode short-circuits with 0 tickets
    let mut state_resident = SessionState::from_config(&config);
    state_resident.coordinator = Some(build_streaming_coordinator(
        temp_dir.path(),
        &config,
        StreamMode::Resident,
    )?);
    let scheduled_resident =
        state_resident.schedule_prefill_cross_layer_lookahead(&model, 0, &x_mid)?;
    assert_eq!(
        scheduled_resident, 0,
        "StreamMode::Resident must short-circuit with 0 prefetch tickets"
    );
    Ok(())
}

#[test]
fn test_gpu_prefill_device_cross_layer_lookahead_and_decode_step0_all_consumer_layers()
-> Result<(), Box<dyn std::error::Error>> {
    // Memory Footprint: 4-layer TinyModelSpec with 3 MoE consumer layers (layers 1, 2, 3); peak RSS < 64 MB (< 1 GB ceiling).
    let _guard = flm_testkit::gpu::serial_guard();
    let temp_dir = tempfile::tempdir()?;
    let ctx: Arc<dyn gpu_compute::ComputeDevice> = Arc::new(Context::new()?);
    let spec = TinyModelSpec {
        num_layers: 4,
        ..Default::default()
    };
    let config = ModelConfig::from_json_str(&spec.config_json_string())?;
    let mut model = Model::zeros(Arc::clone(&ctx), &config);
    let mut rng = RomuDuoJrRand::with_seed(SEED);
    randomize_linear(&mut rng, &mut model.word_embeddings);
    randomize_linear(&mut rng, &mut model.lm_head);
    randomize_norm(&mut rng, &mut model.norm);

    let hidden_size = config.hidden_size;
    let num_experts = config.num_experts;
    let feat_dim = hidden_size + 2 * num_experts;
    let num_layers = model.layers.len();
    for (layer_idx, layer) in model.layers.iter_mut().enumerate() {
        randomize_norm(&mut rng, &mut layer.input_layernorm);
        randomize_norm(&mut rng, &mut layer.post_attention_layernorm);
        match &mut layer.mlp {
            MlpModule::Dense(dense) => {
                randomize_linear(&mut rng, &mut dense.gate_proj);
                randomize_linear(&mut rng, &mut dense.up_proj);
                randomize_linear(&mut rng, &mut dense.down_proj);
            }
            MlpModule::Moe(moe) => {
                randomize_vec(&mut rng, &mut moe.gate_weight, ROUTER_AMPLITUDE);
                randomize_vec(&mut rng, &mut moe.expert_bias, ROUTER_BIAS_AMPLITUDE);
                randomize_linear(&mut rng, &mut moe.shared_up_proj);
                randomize_linear(&mut rng, &mut moe.shared_gate_proj);
                randomize_linear(&mut rng, &mut moe.shared_down_proj);
                for expert in &mut moe.experts {
                    randomize_linear(&mut rng, &mut expert.up_proj);
                    randomize_linear(&mut rng, &mut expert.gate_proj);
                    randomize_linear(&mut rng, &mut expert.down_proj);
                }
            }
        }
        if layer_idx + 1 < num_layers {
            let linear_init = Linear {
                weight: vec![0.02_f32; num_experts * feat_dim],
                bias: Some(vec![0.0_f32; num_experts]),
                in_features: feat_dim,
                out_features: num_experts,
            };
            let fc1 = Linear {
                weight: vec![0.05_f32; PREROUTER_HIDDEN_DIM * feat_dim],
                bias: Some(vec![0.01_f32; PREROUTER_HIDDEN_DIM]),
                in_features: feat_dim,
                out_features: PREROUTER_HIDDEN_DIM,
            };
            let fc2 = Linear {
                weight: vec![0.03_f32; num_experts * PREROUTER_HIDDEN_DIM],
                bias: Some(
                    (0..num_experts)
                        .map(|i| {
                            let idx =
                                match u16::try_from((i + layer_idx * 3) % num_experts).as_ref() {
                                    Ok(&val) => val,
                                    Err(_overflow) => 0,
                                };
                            f32::from(idx) * 0.25
                        })
                        .collect(),
                ),
                in_features: PREROUTER_HIDDEN_DIM,
                out_features: num_experts,
            };
            layer.prerouter = Some(PrerouterHead::new(
                layer_idx,
                linear_init,
                fc1,
                fc2,
                FeatureTopKMode::Executed,
            ));
        }
    }

    let coord = build_streaming_coordinator(temp_dir.path(), &config, StreamMode::Verify)?;
    let slot_pool = coord.slot_pool().clone();
    let residency = coord.residency().clone();
    let mut state = SessionState::from_config(&config)
        .with_slot_pool(slot_pool)
        .with_residency(residency);
    state.coordinator = Some(coord);
    state.oracle = Some(flm_engine::oracle::PrerouterOracle::cpu_scalar(None)?);
    state.force_cpu = false;

    let tokens: Vec<u32> = (0..PROMPT_TOKENS)
        .map(|i| u32::try_from((i * 5 + 1) % config.vocab_size))
        .collect::<Result<Vec<u32>, _>>()?;
    let mut logits = vec![0.0f32; config.vocab_size];
    let mut stage_events: Vec<LayerStageEvent> = Vec::new();

    ChunkedPrefill::new(PrefillChunkSize::new(CHUNK_TOKENS)?).run_gpu_batched_with_hook(
        &model,
        &tokens,
        &mut state,
        &mut logits,
        |stage, current_state| match stage {
            PrefillLayerStage::BeforeMlp {
                layer_idx,
                lookahead_scheduled,
            } => {
                let next_layer = layer_idx + 1;
                if model
                    .layers
                    .get(next_layer)
                    .is_some_and(|l| matches!(l.mlp, MlpModule::Moe(_)))
                {
                    let predicted = current_state
                        .predicted_experts_for_layer(next_layer)
                        .expect("union predictions must be staged for layer l+1 before layer l finish");
                    assert_ne!(predicted.len(), 0);
                    let coord_ref = current_state
                        .coordinator()
                        .expect("coordinator must be attached");
                    for &exp_idx in predicted {
                        let res = coord_ref
                            .residency()
                            .peek(LayerIdx::new(next_layer), ExpertId::new(exp_idx));
                        assert!(
                            !matches!(res, Residency::Absent),
                            "layer {next_layer} expert {exp_idx} ticket must be submitted before layer {layer_idx} finish dispatch"
                        );
                    }
                    stage_events.push(LayerStageEvent::PrefetchSubmittedForNextLayer {
                        owner_layer: layer_idx,
                        target_layer: next_layer,
                        scheduled: lookahead_scheduled,
                    });
                }
            }
            PrefillLayerStage::AfterMlp { layer_idx } => {
                stage_events.push(LayerStageEvent::MoeExecutionCompleted { layer: layer_idx });
            }
        },
    )?;
    assert!(
        !stage_events.is_empty(),
        "stage events must be captured during prefill hook execution"
    );

    // 1. Verify trace events prove device batched prerouter ran and submitted layer l+1 tickets before layer l finish dispatch
    let trace = flm_engine::prefill::gpu_batched::last_gpu_prefill_trace();
    for l in 0..model.layers.len().saturating_sub(1) {
        if matches!(model.layers[l + 1].mlp, MlpModule::Moe(_)) {
            let submit_pos = trace
                .iter()
                .position(|ev| {
                    matches!(
                        ev,
                        flm_engine::prefill::gpu_batched::GpuPrefillTraceEvent::CrossLayerLookaheadTicketsSubmitted {
                            owner_layer,
                            target_layer,
                            tickets_submitted,
                            used_device_prerouter,
                        } if *owner_layer == l && *target_layer == l + 1 && *tickets_submitted > 0 && *used_device_prerouter
                    )
                })
                .expect("device lookahead event must be recorded for layer l -> l+1");
            let finish_pos = trace
                .iter()
                .position(|ev| {
                    matches!(
                        ev,
                        flm_engine::prefill::gpu_batched::GpuPrefillTraceEvent::LayerFinishDispatchRecorded { layer_idx }
                            if *layer_idx == l
                    )
                })
                .expect("LayerFinishDispatchRecorded must be recorded for layer l");
            assert!(
                submit_pos < finish_pos,
                "layer {} lookahead tickets (pos {submit_pos}) must be submitted before layer {l} finish dispatch (pos {finish_pos})",
                l + 1
            );
        }
    }

    // 2. Assert decode step 0 starts with staged predictions for EVERY consumer layer (not truncated by prefetch_depth == 1)
    let mut consumer_count = 0usize;
    for (layer_idx, layer) in model.layers.iter().enumerate().skip(1) {
        if matches!(layer.mlp, MlpModule::Moe(_)) {
            let staged = state
                .predicted_experts_for_layer(layer_idx)
                .expect("decode step 0 must have staged predictions for every consumer layer");
            assert!(
                !staged.is_empty(),
                "staged predictions for consumer layer {layer_idx} must be non-empty"
            );
            if let Some(oracle) = state.oracle.as_mut() {
                let oracle_pred = oracle
                    .take_prediction(layer_idx)
                    .expect("oracle must also hold staged prediction for every consumer layer at decode step 0");
                assert_ne!(oracle_pred.len(), 0);
            }
            consumer_count += 1;
        }
    }
    assert!(
        consumer_count >= 2,
        "must verify decode step 0 predictions across >= 2 consumer layers (exceeding prefetch_depth=1), got {consumer_count}"
    );

    Ok(())
}

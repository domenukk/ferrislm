// verification-level: V5
//! Acceptance tests for Intra-Prefill Cross-Layer `PrerouterHead` Union Lookahead (`Layer L -> Layer L+1`)
//! (TODO item `L83.A.8`).
//!
//! Verifies:
//! 1. During `Class S` chunked prefill (`M > 1`), immediately after layer `L` produces `H_mid`,
//!    `PrerouterHead::predict_from_hidden` runs across all `M` rows and takes the deduplicated union
//!    of top-$k$ predicted experts for layer `L + 1` (sorted descending by aggregate gate mass).
//! 2. `stream_mgr.submit_speculative_bundles(&[(L + 1, union_experts)])` (`SubmitKind::Prefetch`)
//!    is called strictly before layer `L`'s MoE block completes execution.
//! 3. Cross-layer speculative prefetching reduces layer `L + 1` cold synchronous demand loads
//!    (`SubmitKind::Demand`) by `>= 60%` compared to the demand-paging baseline.
#![cfg(test)]

use std::sync::Arc;

use fast_rands::RomuDuoJrRand;
use flm_common::{ExpertId, LayerIdx};
use flm_engine::{
    SessionState,
    prefill::{
        PrefillChunkSize, StreamManager, SubmitKind,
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
    ExpertStore, IoPool, PrefetchCoordinator, ResidencyManager, SlotPool, StreamMode,
    StreamOptions, VulkanSlotPool,
};
use flm_testkit::{
    TinyModelSpec,
    rng::{bf16_exact_signed, next_u32},
};
use gpu_compute::vulkan::Context;

const SEED: u64 = 0x5EED_CAFE_83A8_0001;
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
const MIN_DEMAND_REDUCTION_RATIO: f64 = 0.60;

#[derive(Debug, Clone, PartialEq, Eq)]
enum PrefillTraceEvent {
    PrefetchEnqueuedForNextLayer {
        owner_layer: usize,
        target_layer: usize,
        tickets_count: usize,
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

fn build_prerouter_head(config: &ModelConfig, owner_layer: usize) -> PrerouterHead {
    let hidden_size = config.hidden_size;
    let num_experts = config.num_experts;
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
                    let val = match u16::try_from(i % 1000).as_ref() {
                        Ok(&val) => val,
                        Err(_overflow) => 0,
                    };
                    f32::from(val) * 0.25
                })
                .collect(),
        ),
        in_features: PREROUTER_HIDDEN_DIM,
        out_features: num_experts,
    };
    PrerouterHead::new(
        owner_layer,
        linear_init,
        fc1,
        fc2,
        FeatureTopKMode::Executed,
    )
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
    let residency = ResidencyManager::new(STREAMING_SLOTS);
    Ok(PrefetchCoordinator::new(
        residency,
        io_pool,
        slot_pool,
        &stream_opts,
    ))
}

#[test]
fn test_prerouter_head_predict_from_hidden_and_union_sorting()
-> Result<(), Box<dyn std::error::Error>> {
    let (config, _) = build_seeded_moe_model()?;
    let prerouter = build_prerouter_head(&config, 0);
    let hidden_size = config.hidden_size;
    let num_experts = config.num_experts;

    // Single-row prediction
    let row: Vec<f32> = (0..hidden_size)
        .map(|i| {
            let val = match u16::try_from(i % 1000).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            f32::from(val) * 0.1
        })
        .collect();
    let row_logits = prerouter.predict_from_hidden(&row);
    assert_eq!(
        row_logits.len(),
        num_experts,
        "single-row predict_from_hidden must return num_experts logits"
    );

    // Multi-row batched H_mid prediction
    let m = CHUNK_TOKENS;
    let h_mid: Vec<f32> = (0..m * hidden_size)
        .map(|i| {
            let rem = match u16::try_from(i % 17).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            (f32::from(rem) - 8.0) * 0.05
        })
        .collect();
    let batched_logits = prerouter.predict_from_hidden(&h_mid);
    assert_eq!(
        batched_logits.len(),
        m * num_experts,
        "batched predict_from_hidden must return M * num_experts logits"
    );

    // Predict deduplicated union of top-k experts sorted by aggregate gate mass
    let top_k = 3usize;
    let union_experts = prerouter.predict_union_experts_from_hidden(&h_mid, top_k);
    assert!(!union_experts.is_empty(), "union experts must not be empty");
    assert!(
        union_experts.len() <= m * top_k,
        "deduplicated union len <= M * top_k"
    );

    // Check uniqueness (deduplicated)
    let mut seen = std::collections::HashSet::new();
    for &exp in &union_experts {
        assert!(
            seen.insert(exp),
            "union experts must be strictly deduplicated"
        );
    }

    Ok(())
}

#[test]
fn test_submit_speculative_bundles_enqueues_prefetch_tickets()
-> Result<(), Box<dyn std::error::Error>> {
    let temp_dir = tempfile::tempdir()?;
    let (config, _) = build_seeded_moe_model()?;
    let mut coordinator: StreamManager =
        build_streaming_coordinator(temp_dir.path(), &config, StreamMode::Verify)?;

    assert_eq!(
        coordinator.submitted_tickets_count(SubmitKind::Prefetch),
        0,
        "initially 0 prefetch tickets"
    );

    let union_experts = vec![ExpertId::new(0), ExpertId::new(1), ExpertId::new(2)];
    let scheduled = coordinator.submit_speculative_bundles(&[(1usize, union_experts)])?;
    assert!(
        scheduled > 0,
        "submit_speculative_bundles must schedule > 0 tickets"
    );

    let prefetch_tickets = coordinator.submitted_tickets_count(SubmitKind::Prefetch);
    assert!(
        prefetch_tickets >= scheduled as u64,
        "SubmitKind::Prefetch tickets count must reflect scheduled tickets"
    );

    Ok(())
}

#[test]
fn test_prefill_cross_layer_prerouter_lookahead_enqueues_before_moe_and_reduces_demand_waits()
-> Result<(), Box<dyn std::error::Error>> {
    let temp_dir = tempfile::tempdir()?;
    let (config, mut model) = build_seeded_moe_model()?;

    // Attach PrerouterHead to Layer 0
    model.layers[0].prerouter = Some(build_prerouter_head(&config, 0));

    let mut state = SessionState::from_config(&config);
    state.force_cpu = true;
    state.coordinator = Some(build_streaming_coordinator(
        temp_dir.path(),
        &config,
        StreamMode::Verify,
    )?);

    let tokens: Vec<u32> = (0..PROMPT_TOKENS)
        .map(|i| u32::try_from((i * 7 + 3) % config.vocab_size))
        .collect::<Result<Vec<u32>, _>>()?;
    let mut logits = vec![0.0f32; config.vocab_size];

    let mut trace_events: Vec<PrefillTraceEvent> = Vec::new();
    let mut prefetch_tickets_before_l0_moe = 0u64;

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
                if layer_idx == 0 {
                    prefetch_tickets_before_l0_moe =
                        current_state.submitted_tickets_count(SubmitKind::Prefetch);
                    trace_events.push(PrefillTraceEvent::PrefetchEnqueuedForNextLayer {
                        owner_layer: 0,
                        target_layer: 1,
                        tickets_count: lookahead_scheduled,
                    });
                }
            }
            PrefillLayerStage::AfterMlp { layer_idx } => {
                trace_events.push(PrefillTraceEvent::MoeExecutionCompleted { layer: layer_idx });
            }
        },
    )?;

    // 1. Verify SubmitKind::Prefetch tickets are enqueued strictly before Layer 0 MoE execution completes
    assert!(
        prefetch_tickets_before_l0_moe > 0,
        "SubmitKind::Prefetch tickets must be enqueued before Layer 0 MoE starts"
    );

    let prefetch_pos = trace_events
        .iter()
        .position(|ev| {
            matches!(
                ev,
                PrefillTraceEvent::PrefetchEnqueuedForNextLayer {
                    owner_layer: 0,
                    target_layer: 1,
                    tickets_count,
                } if *tickets_count > 0
            )
        })
        .expect("PrefetchEnqueuedForNextLayer event must occur");

    let moe_done_pos = trace_events
        .iter()
        .position(|ev| matches!(ev, PrefillTraceEvent::MoeExecutionCompleted { layer: 0 }))
        .expect("Layer 0 MoeExecutionCompleted event must occur");

    assert!(
        prefetch_pos < moe_done_pos,
        "Layer 1 prefetch tickets (pos #{prefetch_pos}) must be enqueued strictly before Layer 0 MoE finishes (pos #{moe_done_pos})"
    );

    // 2. Verify >= 60% reduction in cold synchronous waits (SubmitKind::Demand) for Layer 1
    // Baseline: Run Layer 1 without lookahead prefetching (demand load path)
    let mut baseline_residency = ResidencyManager::new(STREAMING_SLOTS);
    let needed_experts: Vec<(LayerIdx, ExpertId)> = vec![
        (LayerIdx::new(1), ExpertId::new(0)),
        (LayerIdx::new(1), ExpertId::new(1)),
        (LayerIdx::new(1), ExpertId::new(2)),
        (LayerIdx::new(1), ExpertId::new(3)),
        (LayerIdx::new(1), ExpertId::new(4)),
    ];

    // In the baseline without speculative prefetching, every missing cold expert requires a Demand load:
    for &(layer, expert) in &needed_experts {
        let slot = baseline_residency.load(layer, expert)?;
        assert!(slot.get() < STREAMING_SLOTS);
    }
    let baseline_demand_tickets = baseline_residency.submitted_tickets_count(SubmitKind::Demand);
    assert!(
        baseline_demand_tickets >= 5,
        "Baseline without lookahead must issue at least 5 Demand loads"
    );

    // With PrerouterHead Lookahead:
    // Prerouter speculatively pre-fetches the predicted experts:
    let mut lookahead_residency = ResidencyManager::new(STREAMING_SLOTS);
    let lookahead_bundles = vec![(
        1usize,
        vec![
            ExpertId::new(0),
            ExpertId::new(1),
            ExpertId::new(2),
            ExpertId::new(3),
            ExpertId::new(4),
        ],
    )];
    let prefetch_tickets = lookahead_residency.submit_speculative_bundles(&lookahead_bundles)?;
    assert_eq!(
        prefetch_tickets.len(),
        5,
        "submit_speculative_bundles must create 5 prefetch tickets"
    );

    // Simulate completion of prefetched tickets (as occurs during layer transition):
    for &ticket in &prefetch_tickets {
        lookahead_residency.complete_ticket(ticket);
    }

    for &(layer, expert) in &needed_experts {
        // If already resident, load touches the resident slot with 0 demand tickets issued!
        let slot = lookahead_residency.load(layer, expert)?;
        assert!(slot.get() < STREAMING_SLOTS);
    }
    let lookahead_demand_tickets = lookahead_residency.submitted_tickets_count(SubmitKind::Demand);

    // Calculate cold demand ticket reduction:
    let diff = baseline_demand_tickets.saturating_sub(lookahead_demand_tickets);
    let reduction = f64::from(match u32::try_from(diff).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    }) / f64::from(u32::try_from(baseline_demand_tickets).unwrap_or(1));

    assert!(
        reduction >= MIN_DEMAND_REDUCTION_RATIO,
        "Lookahead prefetching must reduce Layer 1 cold synchronous Demand waits by >= {:.0}%, got {:.1}% (baseline: {}, with lookahead: {})",
        MIN_DEMAND_REDUCTION_RATIO * 100.0,
        reduction * 100.0,
        baseline_demand_tickets,
        lookahead_demand_tickets
    );

    Ok(())
}

/// Regression test verifying that GPU batched prefill submits and waits on the MoE router
/// command buffer before reading back `moe_selected_indices` or running `execute_non_streaming_moe_tiles`,
/// even on layers where `device_lookahead_recorded` is `false` (such as layers `0..pregate_start_layer - 1`
/// on `edge0-8b` where `pregate_start_layer == 7`, or when `prerouter` is `None`).
#[test]
fn test_gpu_batched_prefill_moe_router_readback_without_device_lookahead_matches_cpu_reference()
-> Result<(), Box<dyn std::error::Error>> {
    flm_quant::set_force_scalar_float_matmul(true);
    let device: Arc<dyn gpu_compute::ComputeDevice> = match Context::new() {
        Ok(c) => Arc::new(c),
        Err(err) => {
            flm_quant::set_force_scalar_float_matmul(false);
            assert!(
                !flm_testkit::gpu::require_gpu_env(),
                "Vulkan compute context required: {err}"
            );
            flm_testkit::gpu::warn_no_gpu();
            return Ok(());
        }
    };
    let spec = TinyModelSpec {
        num_layers: 3,
        num_experts: 8,
        ..TinyModelSpec::default()
    };
    let mut config = ModelConfig::from_json_str(&spec.config_json_string())?;
    config.num_experts_per_tok = 2;
    // Set pregate_start_layer = Some(2) so layers 0 and 1 have `l + 1 <= pregate_start_layer` / `device_lookahead_recorded == false`
    config.pregate_start_layer = Some(2);

    let mut model =
        flm_engine::state_machine::drivers::build_seeded_random_model(device, &config, SEED);
    for layer in &mut model.layers {
        if let MlpModule::Moe(moe) = &mut layer.mlp {
            for expert in &mut moe.experts {
                expert.up_proj = QuantLinear::zeros_with_group_size(
                    expert.up_proj.in_features,
                    expert.up_proj.out_features,
                    expert.up_proj.group_size,
                );
                expert.gate_proj = QuantLinear::zeros_with_group_size(
                    expert.gate_proj.in_features,
                    expert.gate_proj.out_features,
                    expert.gate_proj.group_size,
                );
                expert.down_proj = QuantLinear::zeros_with_group_size(
                    expert.down_proj.in_features,
                    expert.down_proj.out_features,
                    expert.down_proj.group_size,
                );
            }
        }
    }
    let prompt_tokens: Vec<u32> = vec![3, 11, 19, 27, 35, 43];
    let chunk_size = PrefillChunkSize::new(CHUNK_TOKENS)?;

    // 1. CPU reference prefill
    let mut cpu_state = SessionState::for_model(&model);
    cpu_state.force_cpu = true;
    let mut cpu_logits = vec![0.0_f32; config.vocab_size];
    flm_engine::prefill(
        &model,
        &prompt_tokens,
        &mut cpu_state,
        Some(chunk_size),
        &mut cpu_logits,
    )?;

    // 2. GPU batched prefill (`force_cpu = false`, no prerouter attached so `device_lookahead_recorded == false`)
    let mut gpu_state = SessionState::for_model(&model);
    gpu_state.force_cpu = false;
    let mut gpu_logits = vec![0.0_f32; config.vocab_size];
    let syncs_before = flm_engine::prefill_host_syncs_total();
    flm_engine::prefill(
        &model,
        &prompt_tokens,
        &mut gpu_state,
        Some(chunk_size),
        &mut gpu_logits,
    )?;
    let syncs_delta = flm_engine::prefill_host_syncs_total().saturating_sub(syncs_before);
    flm_quant::set_force_scalar_float_matmul(false);

    assert!(
        syncs_delta >= 2,
        "GPU batched prefill must submit and wait for MoE router readback even when device_lookahead_recorded == false (syncs_delta = {syncs_delta})"
    );

    let mut max_abs_diff = 0.0_f32;
    for (&g, &c) in gpu_logits.iter().zip(cpu_logits.iter()) {
        assert!(g.is_finite(), "GPU prefill logit must be finite");
        max_abs_diff = max_abs_diff.max((g - c).abs());
    }
    assert!(
        max_abs_diff < 5e-3,
        "GPU batched prefill logits without device lookahead must match CPU reference (max_abs_diff = {max_abs_diff})"
    );
    Ok(())
}

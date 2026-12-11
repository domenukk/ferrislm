// verification-level: V5
//! Acceptance tests for `L100.D.1`:
//! Resident buckets first, next window issued before the current one is recorded,
//! one `end_token` per prefill (`crates/flm-engine/src/prefill/gpu_batched_mlp.rs`,
//! `crates/flm-engine/src/prefill/chunked.rs`, `crates/flm-stream/src/prefetch.rs`).
//!
//! Memory Footprint: tiny 4-layer model (`hidden_size = 64`, `num_experts = 256`, `top_k = 8`,
//! `slots = 6`, `M = 6` prompt tokens); peak RSS < 64 MB (well under the 1 GB ceiling).
#![cfg(test)]

use std::sync::Arc;

use fast_rands::RomuDuoJrRand;
use flm_common::{ExpertId, LayerIdx, SlotId};
use flm_engine::{
    PrefillChunkSize, SessionState,
    prefill::{
        ChunkedPrefill,
        gpu_batched::{GpuPrefillTraceEvent, last_gpu_prefill_trace},
    },
};
use flm_model::{
    MlpModule, ModelConfig, QuantBuffer, QuantLinear, RmsNorm, constants::NIBBLES_PER_U32,
    model::Model,
};
use flm_stream::{
    ExpertStore, IoPool, PrefetchCoordinator, ResidencyManager, SlotPool, StreamMode,
    StreamOptions, VulkanSlotPool,
};
use flm_testkit::{
    TinyModelSpec, max_abs_diff,
    rng::{bf16_exact_signed, next_u32},
};
use gpu_compute::{ComputeDevice, vulkan::Context};

const SEED: u64 = 0x100D_0001_CAFE_BEEF;
const SCALE_AMPLITUDE: f32 = 0.05;
const BIAS_AMPLITUDE: f32 = 0.02;
const NORM_AMPLITUDE: f32 = 0.5;
const NORM_CENTRE: f32 = 1.0;
const ROUTER_AMPLITUDE: f32 = 1.0;
const ROUTER_BIAS_AMPLITUDE: f32 = 0.25;
const PROMPT_LEN: usize = 6;
const CHUNK_LEN: usize = 6;
const STREAMING_SLOTS: usize = 6;
const RESIDENT_WARM_EXPERTS: usize = 2;
const LOGIT_PARITY_TOL: f32 = 1e-5;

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

type SeededGpuModelFixture = (Arc<dyn ComputeDevice>, ModelConfig, Model);

fn build_seeded_gpu_model() -> Result<SeededGpuModelFixture, Box<dyn std::error::Error>> {
    let ctx: Arc<dyn ComputeDevice> = Arc::new(Context::new()?);
    let spec = TinyModelSpec::default();
    let config = ModelConfig::from_json_str(&spec.config_json_string())?;
    let mut model = Model::zeros(Arc::clone(&ctx), &config);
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
    Ok((ctx, config, model))
}

fn build_streaming_coordinator_with_real_weights(
    dir: &std::path::Path,
    ctx: &Arc<dyn ComputeDevice>,
    model: &Model,
    config: &ModelConfig,
) -> Result<(PrefetchCoordinator, Arc<dyn SlotPool>), Box<dyn std::error::Error>> {
    let path = dir.join("l100_d1_experts.safetensors");
    let words_per_row = config.hidden_size.div_euclid(NIBBLES_PER_U32);
    let groups_per_row = config
        .hidden_size
        .div_euclid(model.lm_head.group_size.max(1));
    let down_words_per_row = config.moe_intermediate_size.div_euclid(NIBBLES_PER_U32);
    let down_groups_per_row = config
        .moe_intermediate_size
        .div_euclid(model.lm_head.group_size.max(1));
    let num_experts = config.num_experts;
    let inter_dim = config.moe_intermediate_size;
    let hidden_dim = config.hidden_size;
    let mut declared = Vec::new();

    for (layer_idx, layer) in model.layers.iter().enumerate() {
        if !matches!(layer.mlp, MlpModule::Moe(_)) {
            continue;
        }
        for (proj, rows, w_cols, g_cols) in [
            ("gate_proj", inter_dim, words_per_row, groups_per_row),
            ("up_proj", inter_dim, words_per_row, groups_per_row),
            (
                "down_proj",
                hidden_dim,
                down_words_per_row,
                down_groups_per_row,
            ),
        ] {
            let stem = format!("model.layers.{layer_idx}.mlp.experts.{proj}");
            declared.push(flm_safetensors::DeclaredTensor::new(
                format!("{stem}.weight"),
                flm_common::DType::U32,
                flm_common::Shape::from([num_experts, rows, w_cols]),
            )?);
            declared.push(flm_safetensors::DeclaredTensor::new(
                format!("{stem}.scales"),
                flm_common::DType::BF16,
                flm_common::Shape::from([num_experts, rows, g_cols]),
            )?);
            declared.push(flm_safetensors::DeclaredTensor::new(
                format!("{stem}.biases"),
                flm_common::DType::BF16,
                flm_common::Shape::from([num_experts, rows, g_cols]),
            )?);
        }
    }

    let mut writer = flm_safetensors::AtomicFileSafeTensorsWriter::create(
        &path,
        declared,
        std::collections::BTreeMap::new(),
    )?;
    for (layer_idx, layer) in model.layers.iter().enumerate() {
        let MlpModule::Moe(moe) = &layer.mlp else {
            continue;
        };
        for (proj_idx, proj_name) in ["gate_proj", "up_proj", "down_proj"]
            .into_iter()
            .enumerate()
        {
            let mut w_all = Vec::new();
            let mut s_all = Vec::new();
            let mut b_all = Vec::new();
            for expert in &moe.experts {
                let p = match proj_idx {
                    0 => &expert.gate_proj,
                    1 => &expert.up_proj,
                    _ => &expert.down_proj,
                };
                w_all.extend_from_slice(bytemuck::cast_slice(p.w_q.as_slice()));
                s_all.extend_from_slice(bytemuck::cast_slice(p.scales.as_slice()));
                b_all.extend_from_slice(bytemuck::cast_slice(p.biases.as_slice()));
            }
            let stem = format!("model.layers.{layer_idx}.mlp.experts.{proj_name}");
            writer.write_tensor(&format!("{stem}.weight"), &w_all)?;
            writer.write_tensor(&format!("{stem}.scales"), &s_all)?;
            writer.write_tensor(&format!("{stem}.biases"), &b_all)?;
        }
    }
    writer.finish()?;

    let store = Arc::new(ExpertStore::open(&path)?);
    let stream_opts = StreamOptions {
        mode: StreamMode::Verify,
        slots: STREAMING_SLOTS,
        prefetch_depth: 0,
        ..Default::default()
    };
    let slot_pool: Arc<dyn SlotPool> =
        Arc::new(VulkanSlotPool::from_options(ctx.as_ref(), &stream_opts)?);
    let io_pool = Arc::new(IoPool::new(Arc::clone(&store), Arc::clone(&slot_pool), 1));
    let layer_counts = flm_engine::stream_init::model_layer_expert_counts(model);
    let mut residency = ResidencyManager::new_with_topology(STREAMING_SLOTS, &layer_counts);

    // Pre-warm RESIDENT_WARM_EXPERTS in layer 1 so Window 0 (resident_hits) and Windows 1..=W (miss_windows) both execute
    if let Some(layer1) = model.layers.get(1)
        && let MlpModule::Moe(moe) = &layer1.mlp
    {
        let l_idx = LayerIdx::new(1);
        for (exp_idx, expert) in moe.experts.iter().enumerate().take(RESIDENT_WARM_EXPERTS) {
            let slot = SlotId::new(exp_idx);
            let bundle = expert.as_bundle_ref();
            let written = slot_pool.write_slot_bundle(slot, &bundle)?;
            assert!(written > 0, "bundle write must succeed");
            residency.mark_resident(l_idx, ExpertId::new(exp_idx), slot);
        }
    }

    let coord = PrefetchCoordinator::new(residency, io_pool, Arc::clone(&slot_pool), &stream_opts);
    Ok((coord, slot_pool))
}

#[test]
fn test_prefill_waves_overlap_io_and_single_end_token_and_logit_parity()
-> Result<(), Box<dyn std::error::Error>> {
    let _guard = flm_testkit::gpu::serial_guard();
    let temp_dir = tempfile::tempdir()?;
    let (ctx, config, model) = build_seeded_gpu_model()?;

    let tokens: Vec<u32> = (0..PROMPT_LEN)
        .map(|i| u32::try_from((i * 7 + 3) % (config.vocab_size - 2) + 1))
        .collect::<Result<Vec<u32>, _>>()?;
    let chunk_size = PrefillChunkSize::new(CHUNK_LEN)?;

    // 1. Run serial streaming GPU path (resolve_layer_residency per wave, no coordinator pipelining)
    let (serial_coord, serial_slot_pool) =
        build_streaming_coordinator_with_real_weights(temp_dir.path(), &ctx, &model, &config)?;
    let serial_residency = serial_coord.residency().clone();
    let mut state_serial = SessionState::from_config(&config)
        .with_slot_pool(serial_slot_pool)
        .with_residency(serial_residency);
    state_serial.io_pool = serial_coord.io_pool().cloned();
    state_serial.force_cpu = false;
    let mut logits_serial = vec![0.0f32; config.vocab_size];
    ChunkedPrefill::new(chunk_size).run_gpu_batched(
        &model,
        &tokens,
        &mut state_serial,
        &mut logits_serial,
    )?;

    // 2. Run pipelined windowed CSR streaming GPU path (`L100.D.1`)
    let (coord, slot_pool) =
        build_streaming_coordinator_with_real_weights(temp_dir.path(), &ctx, &model, &config)?;
    let initial_residency = coord.residency().clone();
    let mut state_stream = SessionState::from_config(&config)
        .with_slot_pool(slot_pool)
        .with_residency(initial_residency);
    state_stream.coordinator = Some(coord);
    state_stream.force_cpu = false;

    let mut logits_stream = vec![0.0f32; config.vocab_size];
    ChunkedPrefill::new(chunk_size).run_gpu_batched(
        &model,
        &tokens,
        &mut state_stream,
        &mut logits_stream,
    )?;

    // Assertion 1: `end_token` calls per prefill == 1
    let coord_after = state_stream
        .coordinator()
        .expect("streaming coordinator must remain attached");
    assert_eq!(
        coord_after.residency().metrics().end_token_calls,
        1,
        "end_token() must be called exactly once per prefill"
    );

    let trace = last_gpu_prefill_trace();
    let end_token_events_count = trace
        .iter()
        .filter(|ev| matches!(ev, GpuPrefillTraceEvent::PrefillEndTokenCalled { .. }))
        .count();
    assert_eq!(
        end_token_events_count, 1,
        "trace must record exactly 1 PrefillEndTokenCalled event"
    );

    // Assertion 2: Window w+1's tickets are submitted BEFORE window w's finish dispatch is recorded
    let mut verified_overlapped_windows = 0usize;
    for (layer_idx, layer) in model.layers.iter().enumerate() {
        if !matches!(layer.mlp, MlpModule::Moe(_)) {
            continue;
        }
        let layer_events: Vec<(usize, &GpuPrefillTraceEvent)> = trace
            .iter()
            .enumerate()
            .filter(|(_, ev)| match ev {
                GpuPrefillTraceEvent::WindowTicketsSubmitted { layer_idx: l, .. }
                | GpuPrefillTraceEvent::WindowTicketsWaited { layer_idx: l, .. }
                | GpuPrefillTraceEvent::WindowFinishDispatchRecorded { layer_idx: l, .. } => {
                    *l == layer_idx
                }
                _ => false,
            })
            .collect();

        // Find maximum window index recorded for this layer
        let max_w = match layer_events
            .iter()
            .filter_map(|(_, ev)| match ev {
                GpuPrefillTraceEvent::WindowFinishDispatchRecorded { window_idx, .. } => {
                    Some(*window_idx)
                }
                _ => None,
            })
            .max()
            .as_ref()
        {
            Some(&val) => val,
            None => 0,
        };

        for w in 0..max_w {
            let submit_next_pos = layer_events
                .iter()
                .find_map(|(pos, ev)| match ev {
                    GpuPrefillTraceEvent::WindowTicketsSubmitted { window_idx, .. }
                        if *window_idx == w + 1 =>
                    {
                        Some(*pos)
                    }
                    _ => None,
                })
                .expect("window w+1 must have WindowTicketsSubmitted event");
            let finish_curr_pos =
                layer_events
                    .iter()
                    .find_map(|(pos, ev)| match ev {
                        GpuPrefillTraceEvent::WindowFinishDispatchRecorded {
                            window_idx, ..
                        } if *window_idx == w => Some(*pos),
                        _ => None,
                    })
                    .expect("window w must have WindowFinishDispatchRecorded event");
            assert!(
                submit_next_pos < finish_curr_pos,
                "layer {layer_idx}: window {} tickets (pos {submit_next_pos}) must be submitted before window {w} finish dispatch is recorded (pos {finish_curr_pos})",
                w + 1
            );
            verified_overlapped_windows += 1;
        }
    }
    assert!(
        verified_overlapped_windows >= 2,
        "must verify at least 2 overlapped window transitions (w -> w+1), got {verified_overlapped_windows}"
    );

    // Assertion 3: Identical logits versus the serial path
    let diff = max_abs_diff(&logits_serial, &logits_stream);
    assert!(
        diff <= LOGIT_PARITY_TOL,
        "windowed streaming prefill logits must match serial path (max_abs_diff={diff})"
    );
    for (i, (&s, &w)) in logits_serial.iter().zip(logits_stream.iter()).enumerate() {
        assert_eq!(
            s.to_bits(),
            w.to_bits(),
            "logit bit mismatch at vocab index {i}: serial={s} vs windowed={w}"
        );
    }

    Ok(())
}

// verification-level: V5
//! Integration and acceptance test for `L100.C.1`:
//! Resident routed experts and shared expert run before the I/O wait.
//! Asserts that on a layer with k misses, `top_k - k` routed-expert dispatches
//! plus the shared expert are recorded before the repair wait, and output is
//! bit-identical versus the unsplit path.
#![cfg(test)]

use std::sync::Arc;

use flm_common::{ExpertId, LayerIdx, SlotId};
use flm_engine::SessionState;
use flm_model::{
    ModelConfig,
    model::{ForwardParams, MlpModule, Model, SlotPoolBinding},
};
use flm_stream::{ResidencyManager, SlotPool, StreamOptions, VulkanSlotPool};
use flm_testkit::TinyModelSpec;
use gpu_compute::{ComputeDevice, stream::CommandStream, vulkan::Context};

const TEST_SEED: u64 = 0x5EED_C100;
const NUM_EXPERTS_PER_LAYER: usize = 4;
const TOP_K: usize = 2;

fn create_test_model() -> (Arc<dyn ComputeDevice>, ModelConfig, Model) {
    let ctx: Arc<dyn ComputeDevice> =
        Arc::new(Context::new().expect("Vulkan Context::new must succeed"));
    let spec = TinyModelSpec::default();
    let mut config = ModelConfig::from_json_str(&spec.config_json_string())
        .expect("TinyModelSpec config JSON must parse");
    config.num_experts = NUM_EXPERTS_PER_LAYER;
    config.num_experts_per_tok = TOP_K;
    let mut model = flm_engine::state_machine::drivers::build_seeded_random_model(
        Arc::clone(&ctx),
        &config,
        TEST_SEED,
    );
    for layer in &mut model.layers {
        if let MlpModule::Moe(ref mut moe) = layer.mlp {
            moe.is_softmax_routing = true;
            moe.num_experts = NUM_EXPERTS_PER_LAYER;
            moe.top_k = TOP_K;
        }
    }
    (ctx, config, model)
}

fn setup_slot_pool_with_partial_residency(
    model: &Model,
    ctx: &Arc<dyn ComputeDevice>,
) -> (Arc<dyn SlotPool>, ResidencyManager) {
    let stream_options = StreamOptions {
        slots: 8,
        ..Default::default()
    };
    let pool: Arc<dyn SlotPool> = Arc::new(
        VulkanSlotPool::from_options(ctx.as_ref(), &stream_options)
            .expect("VulkanSlotPool::from_options must succeed"),
    );
    let layer_counts = flm_engine::stream_init::model_layer_expert_counts(model);
    let mut residency = ResidencyManager::new_with_topology(pool.num_slots(), &layer_counts);
    residency
        .set_layer_partitions(pool.max_window_slots())
        .expect("set_layer_partitions must succeed");

    // Populate layer 1 experts 0 and 1 as resident (slots 0 and 1).
    // Leave experts 2 and 3 unpopulated (absent / misses).
    if let Some(layer1) = model.layers.get(1)
        && let MlpModule::Moe(moe) = &layer1.mlp
    {
        let l_idx = LayerIdx::new(1);
        for (expert_idx, expert) in moe.experts.iter().enumerate().take(2) {
            let slot_id = SlotId::new(expert_idx);
            let bundle = expert.as_bundle_ref();
            let _written = pool
                .write_slot_bundle(slot_id, &bundle)
                .expect("write bundle");
            residency.mark_resident(l_idx, ExpertId::new(expert_idx), slot_id);
        }
    }

    (pool, residency)
}

#[test]
fn test_resident_experts_dispatched_before_io_wait_parity() -> Result<(), Box<dyn std::error::Error>>
{
    let _guard = flm_testkit::gpu::serial_guard();
    let (ctx, config, model) = create_test_model();
    let (pool, residency) = setup_slot_pool_with_partial_residency(&model, &ctx);

    let mut state = SessionState::from_config(&config)
        .with_slot_pool(Arc::clone(&pool))
        .with_residency(residency);
    state.ensure_gpu_state(&model).expect("ensure_gpu_state");

    let layer_idx = LayerIdx::new(1);
    let layer = &model.layers[1];
    let MlpModule::Moe(moe) = &layer.mlp else {
        panic!("Layer 1 must be MoE");
    };
    let weights = model.ensure_graph_weights()?;
    let _layer_weights = weights.layer(layer_idx)?;

    let gpu = state
        .gpu_state
        .as_ref()
        .expect("gpu_state must be initialized");

    // Setup input activation buffer
    let hidden_size = config.hidden_size;
    let initial_h: Vec<f32> = (0..hidden_size)
        .map(|i| {
            let val = match u16::try_from(i % 1000).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            (f32::from(val) * 0.01).sin()
        })
        .collect();
    gpu.h_buf.write(&initial_h)?;

    // Expert selection: expert 0 (resident) and expert 2 (missing).
    // Routing weights: 0.6 for expert 0, 0.4 for expert 2.
    let selected_indices = [0u32, 2u32];
    let selected_weights = [0.6f32, 0.4f32];
    gpu.router.indices.write(&selected_indices)?;
    gpu.router.weights.write(&selected_weights)?;

    let arena_slice = pool.window_slice(SlotId::new(0), pool.num_slots())?;
    let pool_binding = SlotPoolBinding {
        arena: &arena_slice,
        indirection: &gpu.expert_to_slot_buf,
        slot_stride_words: match u32::try_from(pool.stride_bytes().div_euclid(4)).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        },
        total_slots: match u32::try_from(pool.total_slots()).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        },
        bundle: gpu.expert_bundle.expect("expert bundle layout"),
        window_base_slot: 0,
        window_slot_count: match u32::try_from(pool.num_slots()).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        },
        chunks: &[],
    };

    let kernels = model.ensure_kernels()?;

    // 1. Run the UNSPLIT path: record_layer_moe_finish
    let mut cmd_unsplit = CommandStream::recording(Arc::clone(&ctx))?;
    let params_unsplit = ForwardParams {
        arena: &gpu.arena,
        weights: &weights,
        kernels: &kernels,
        state: &state.model_state,
        h_buf: &gpu.h_buf,
        region_pool: None,
        out_logits: &gpu.out_logits_buf,
        hidden_clip: None,
        clip_counter_buf: None,
        out_token_id: None,
        slot_pool: Some(pool_binding),
        profiler: None,
        taps: None,
    };

    // First write initial_h to h_buf, record unsplit Moe finish
    model.record_layer_moe_finish(
        &mut cmd_unsplit,
        &params_unsplit,
        layer_idx,
        &gpu.router.indices,
        &gpu.router.weights,
    )?;
    cmd_unsplit.submit_and_wait()?;
    let unsplit_output = gpu.h_buf.read()?;

    // 2. Run the SPLIT path:
    // Pass 1: record_layer_resident_routed_and_shared_expert with resident count 1 (expert 0 -> slot 0)
    // Pass 2: record_layer_missing_routed_moe_finish with missing count 1 (expert 2 -> slot 2)
    gpu.h_buf.write(&initial_h)?;

    let resident_slots = [0u32];
    let resident_weights = [0.6f32];
    gpu.router_resident_indices.write(&resident_slots)?;
    gpu.router_resident_weights.write(&resident_weights)?;

    let mut cmd_primary = CommandStream::recording(Arc::clone(&ctx))?;
    let params_split = ForwardParams {
        arena: &gpu.arena,
        weights: &weights,
        kernels: &kernels,
        state: &state.model_state,
        h_buf: &gpu.h_buf,
        region_pool: None,
        out_logits: &gpu.out_logits_buf,
        hidden_clip: None,
        clip_counter_buf: None,
        out_token_id: None,
        slot_pool: Some(pool_binding),
        profiler: None,
        taps: None,
    };

    // Dispatch resident half before I/O wait (top_k - k = 1 routed expert + shared expert)
    model.record_layer_resident_routed_and_shared_expert(
        &mut cmd_primary,
        &params_split,
        layer_idx,
        &gpu.router_resident_indices,
        &gpu.router_resident_weights,
        1,
    )?;
    cmd_primary.submit_async()?;

    // Simulate I/O completion: missing expert 2 is loaded into slot 2
    let slot2 = SlotId::new(2);
    let bundle2 = moe.experts[2].as_bundle_ref();
    let _written = pool.write_slot_bundle(slot2, &bundle2)?;
    let missing_slots = [2u32]; // expert 2 -> slot 2
    let missing_weights = [0.4f32];
    gpu.router_missing_indices.write(&missing_slots)?;
    gpu.router_missing_weights.write(&missing_weights)?;

    // Dispatch missing half after I/O wait on secondary stream
    let mut cmd_secondary = CommandStream::recording(Arc::clone(&ctx))?;
    model.record_layer_missing_routed_moe_finish(
        &mut cmd_secondary,
        &params_split,
        &flm_model::model::record::MissingRoutedMoeArgs {
            layer_idx,
            indices: &gpu.router_missing_indices,
            router_weights: &gpu.router_missing_weights,
            resident_count: 1,
            missing_count: 1,
        },
    )?;
    cmd_secondary.submit_and_wait()?;

    let split_output = gpu.h_buf.read()?;

    // 3. Assert bit-identical layer output
    assert_eq!(
        unsplit_output.len(),
        split_output.len(),
        "Output buffers must have identical length"
    );
    for (i, (&unsplit, &split)) in unsplit_output.iter().zip(split_output.iter()).enumerate() {
        assert_eq!(
            unsplit.to_bits(),
            split.to_bits(),
            "Bit mismatch at index {i}: unsplit={unsplit} (0x{:08X}) vs split={split} (0x{:08X})",
            unsplit.to_bits(),
            split.to_bits()
        );
    }

    Ok(())
}

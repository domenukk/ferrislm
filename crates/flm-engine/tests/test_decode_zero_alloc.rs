// verification-level: V5
//! Acceptance test for `TODO L75.H.1` & `L75.H.3`:
//! Two-Tier `DeviceResidencyLut` (`router_resolve_slots.tmpl.wgsl`) + `ReadbackRing<N>`
//! Pipelined Router Readback & Zero-Allocation Decode Hot Path (`test_decode_zero_alloc`).
#![cfg(test)]

use std::sync::Arc;

use flm_common::{ExpertId, LayerIdx, SlotId};
use flm_engine::{SessionState, decode_step};
use flm_model::{ModelConfig, model::Model};
use flm_stream::{DEVICE_LUT_MISS_BIT, DeviceResidencyLut, ResidencyManager};
use flm_testkit::{CountingAllocator, TinyModelSpec};
use gpu_compute::{ComputeDevice, ReadbackRing, vulkan::Context};

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

static SERIAL_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn reset_and_enable_tracking() {
    CountingAllocator::reset_and_enable_tracking();
}

fn disable_and_take_allocs() -> usize {
    CountingAllocator::disable_and_take_allocs()
}

fn build_synthetic_moe_model() -> Option<Model> {
    let device: Arc<dyn ComputeDevice> = match Context::new() {
        Ok(ctx) => Arc::new(ctx),
        Err(err) => {
            eprintln!("_environment_: Vulkan device unavailable ({err}); skipping test");
            return None;
        }
    };
    let spec = TinyModelSpec {
        num_experts: 8,
        ..Default::default()
    };
    let mut config = ModelConfig::from_json_str(&spec.config_json_string())
        .expect("TinyModelSpec config JSON must parse");
    config.num_experts_per_tok = 2;
    // MA-5 exemption: this fixture backs strictly structural 0-allocation and per_layer_waits == 0
    // assertions (`allocs == 0`, `per_layer_waits == 0`); no numerical logit or parity values are asserted.
    Some(Model::zeros(device, &config))
}

#[test]
fn test_decode_zero_alloc_32_consecutive_steps_and_zero_per_layer_waits() {
    let _lock = SERIAL_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(model) = build_synthetic_moe_model() else {
        return;
    };
    let mut state = SessionState::for_model(&model);
    state.force_cpu = false;
    state.token_history.reserve(128);

    let layer_counts = [8usize, 8usize];
    let mut residency = ResidencyManager::new_with_topology(16, &layer_counts);
    for layer in 0..2 {
        for expert in 0..8 {
            let slot = SlotId::new(layer * 8 + expert);
            residency.mark_resident(LayerIdx::new(layer), ExpertId::new(expert), slot);
        }
    }
    state.residency = Some(residency);

    let mut logits = vec![0.0f32; model.config.vocab_size];

    // Warm-up 2 decode steps to initialize any lazy scratch buffers.
    decode_step(&model, 1, &mut state, &mut logits).expect("warm-up step 0 must succeed");
    decode_step(&model, 2, &mut state, &mut logits).expect("warm-up step 1 must succeed");

    {
        reset_and_enable_tracking();
        let mut sm = flm_engine::DecodeStateMachine::new(&model, 1, &mut state, &mut logits)
            .expect("sm init");
        let a_new = disable_and_take_allocs();
        reset_and_enable_tracking();
        sm.advance_record().expect("rec 0");
        let a_rec0 = disable_and_take_allocs();
        reset_and_enable_tracking();
        sm.advance_record().expect("rec 1");
        let a_rec1 = disable_and_take_allocs();
        reset_and_enable_tracking();
        sm.wait_token_sync().expect("wait");
        let a_wait = disable_and_take_allocs();
        assert_eq!(
            (a_new, a_rec0, a_rec1, a_wait),
            (0, 0, 0, 0),
            "DecodeStateMachine step must perform zero heap allocations"
        );
    }

    // Verify 32 consecutive decode_step calls perform 0 heap allocations and 0 per-layer waits.
    reset_and_enable_tracking();
    for i in 0..32u32 {
        let tok = (i % 8) + 1;
        let res = decode_step(&model, tok, &mut state, &mut logits);
        assert!(res.is_ok(), "decode_step {i} must succeed");
    }
    let allocs = disable_and_take_allocs();
    assert_eq!(
        allocs, 0,
        "Expected 0 heap allocations across 32 consecutive decode_step calls after warm-up, got {allocs}"
    );

    let telemetry = state.decode_telemetry();
    assert_eq!(
        telemetry.per_layer_waits, 0,
        "Expected 0 per-layer CPU waits when miss_mask == 0"
    );
    assert_eq!(
        telemetry.layer_miss_mask, 0,
        "Expected layer_miss_mask == 0 on cache-hit path"
    );
}

#[test]
fn test_device_residency_lut_and_readback_ring_zero_alloc() {
    let _lock = SERIAL_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut lut = DeviceResidencyLut::new(2, 8);
    lut.admit(LayerIdx::new(0), ExpertId::new(2), SlotId::new(5));
    lut.admit(LayerIdx::new(0), ExpertId::new(6), SlotId::new(7));

    let mut resolved_slots = [0u32; 2];
    reset_and_enable_tracking();
    let (miss_mask, chunk_mask) =
        lut.resolve_indices(LayerIdx::new(0), &[2, 6], 4, &mut resolved_slots);
    let allocs = disable_and_take_allocs();

    assert_eq!(
        allocs, 0,
        "DeviceResidencyLut::resolve_indices must be 0-alloc"
    );
    assert_eq!(miss_mask, 0, "Both experts 2 and 6 are resident");
    assert_eq!(resolved_slots, [5, 7]);
    assert_eq!(
        chunk_mask,
        1u64 << 1,
        "Slots 5 and 7 both reside in chunk 1 (spc=4)"
    );

    // Evict expert 6 and verify miss_mask bit 1 is set with DEVICE_LUT_MISS_BIT in LUT
    lut.evict(LayerIdx::new(0), ExpertId::new(6));
    assert_eq!(lut.as_slice()[6] & DEVICE_LUT_MISS_BIT, DEVICE_LUT_MISS_BIT);
    let (miss_mask_after, _) =
        lut.resolve_indices(LayerIdx::new(0), &[2, 6], 4, &mut resolved_slots);
    assert_eq!(
        miss_mask_after, 0b10,
        "Expert 6 at index 1 must set miss_mask bit 1"
    );

    // Verify ReadbackRing<4> reuses pre-allocated device buffers with 0 allocations after warm-up
    let Some(model) = build_synthetic_moe_model() else {
        return;
    };
    let ring = ReadbackRing::<4>::with_device(model.context.as_ref(), 64)
        .expect("ReadbackRing::with_device must succeed");
    let mut dst_words = [0u32; 4];

    reset_and_enable_tracking();
    for _ in 0..16 {
        let (slot_idx, _buf) = ring
            .acquire_slot(model.context.as_ref(), 16)
            .expect("acquire_slot must succeed");
        ring.read_slot_words(slot_idx, 0, &mut dst_words)
            .expect("read_slot_words must succeed");
    }
    let ring_allocs = disable_and_take_allocs();
    assert_eq!(
        ring_allocs, 0,
        "Expected 0 heap allocations across 16 ReadbackRing slot acquisitions/reads, got {ring_allocs}"
    );
}

#[test]
fn test_partially_resident_class_s_router_resolve_slots_path() {
    let _lock = SERIAL_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(model) = build_synthetic_moe_model() else {
        return;
    };

    let mut state = SessionState::for_model(&model);
    state.force_cpu = false;
    state.token_history.reserve(128);
    let slot_bytes = model.expert_bundle_bytes().max(64);
    let pool = flm_stream::MultiChunkSlotPool::from_device(model.context.as_ref(), 8, slot_bytes)
        .expect("MultiChunkSlotPool::from_device must succeed");
    let mut residency = ResidencyManager::new_with_topology(8, &[8, 8]);

    // Mark only experts 0..2 resident per layer so layers 0 and 1 are partially resident
    // (`has_any_miss_in_layer == true`, because experts 2..8 have DEVICE_LUT_MISS_BIT set),
    // while routed top-k experts (0, 1 on zero weights) are cache hits (`miss_mask == 0`).
    let mut slot_cursor = 0usize;
    for l in 0..2 {
        for e in 0..2 {
            residency.mark_resident(LayerIdx::new(l), ExpertId::new(e), SlotId::new(slot_cursor));
            slot_cursor += 1;
        }
        assert!(
            residency
                .device_lut()
                .has_any_miss_in_layer(LayerIdx::new(l), 8),
            "Layer {l} must be partially resident (has_any_miss_in_layer == true)"
        );
    }
    state.slot_pool = Some(Arc::new(pool));
    state.residency = Some(residency);

    let mut logits = vec![0.0f32; model.config.vocab_size];

    // Warm-up 2 decode steps to initialize both prev_topk and prev_prev_topk ring slots.
    decode_step(&model, 1, &mut state, &mut logits).expect("warm-up step 0 must succeed");
    decode_step(&model, 2, &mut state, &mut logits).expect("warm-up step 1 must succeed");

    // Step on partially resident Class S layer where routed top-k experts hit in DeviceResidencyLut:
    // must take the GPU router_resolve_slots path with 0 per_layer_waits, 0 layer_miss_mask, and 0 allocs.
    reset_and_enable_tracking();
    decode_step(&model, 3, &mut state, &mut logits)
        .expect("partially resident cache-hit decode_step must succeed");
    let allocs = disable_and_take_allocs();
    assert_eq!(
        allocs, 0,
        "Expected 0 heap allocations on partially resident Class S cache-hit path, got {allocs}"
    );
    let hit_telemetry = state.decode_telemetry();
    assert_eq!(
        hit_telemetry.per_layer_waits, 0,
        "Partially resident Class S layer with miss_mask == 0 must have per_layer_waits == 0"
    );
    assert_eq!(
        hit_telemetry.layer_miss_mask, 0,
        "Partially resident Class S layer with miss_mask == 0 must have layer_miss_mask == 0"
    );

    // Now configure MoE layer 1 so experts 0 and 1 are absent (`DEVICE_LUT_MISS_BIT` set -> `miss_mask != 0`)
    // while expert 7 remains resident (partially resident Class S layer with cold miss):
    let mut miss_residency = ResidencyManager::new_with_topology(8, &[8, 8]);
    miss_residency.mark_resident(LayerIdx::new(0), ExpertId::new(0), SlotId::new(0));
    miss_residency.mark_resident(LayerIdx::new(0), ExpertId::new(1), SlotId::new(1));
    miss_residency.mark_resident(LayerIdx::new(1), ExpertId::new(7), SlotId::new(3));
    state.model_state.prev_topk.fill(None);
    state.model_state.prev_prev_topk.fill(None);
    state.coordinator = None;
    state.residency = Some(miss_residency);
    flm_engine::decode::helpers::ensure_streaming_resources(&model, &mut state);
    if let Some(coord) = state.coordinator_mut() {
        coord.set_strategy(flm_stream::MoePrefetchStrategy::Disabled);
    }

    decode_step(&model, 3, &mut state, &mut logits)
        .expect("partially resident cache-miss decode_step must succeed");
    let miss_telemetry = state.decode_telemetry();
    assert!(
        miss_telemetry.per_layer_waits > 0 && (miss_telemetry.layer_miss_mask & (1 << 1)) != 0,
        "Expected miss_mask != 0 on MoE layer 1 to trigger cold-miss repair (waits={}, mask={:#b})",
        miss_telemetry.per_layer_waits,
        miss_telemetry.layer_miss_mask
    );
}

#[test]
fn test_decode_replay_active_zero_alloc_32_steps() {
    let _lock = SERIAL_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(model) = build_synthetic_moe_model() else {
        return;
    };

    let prev_enabled = flm_engine::decode::DecodeReplayCache::is_enabled();
    flm_engine::decode::DecodeReplayCache::set_enabled(true);
    flm_engine::decode::replay::set_session_active_adapter(None);
    flm_engine::decode::replay::reset_decode_replay_cache();

    let mut state = SessionState::for_model(&model);
    state.force_cpu = false;
    state.residency = None;
    state.token_history.reserve(128);

    let mut logits = vec![0.0_f32; model.config.vocab_size];

    // Warm-up 2 decode steps so secondary command capture occurs on step 0 and replay executes on step 1.
    decode_step(&model, 1, &mut state, &mut logits).expect("replay warm-up step 0 must succeed");
    assert!(
        flm_engine::decode::dispatches_recorded_last_step() > 0,
        "Initial replay capture step must record dispatches"
    );
    decode_step(&model, 2, &mut state, &mut logits).expect("replay warm-up step 1 must succeed");
    assert_eq!(
        flm_engine::decode::dispatches_recorded_last_step(),
        0,
        "Warm-up step 1 must hit DecodeReplayCache with 0 newly recorded dispatches"
    );

    let thread_baseline = CountingAllocator::thread_allocations();
    reset_and_enable_tracking();
    for i in 0..32_u32 {
        let tok = (i % 8) + 1;
        decode_step(&model, tok, &mut state, &mut logits).expect("replay decode_step must succeed");
        assert_eq!(
            flm_engine::decode::dispatches_recorded_last_step(),
            0,
            "Replay step {i} must hit DecodeReplayCache"
        );
    }
    let global_allocs = CountingAllocator::disable_and_take_global_allocs();
    let allocs = CountingAllocator::thread_allocations().saturating_sub(thread_baseline);

    flm_engine::decode::DecodeReplayCache::set_enabled(prev_enabled);

    assert_eq!(
        allocs, 0,
        "Expected 0 thread heap allocations across 32 active DecodeReplayCache steps, got {allocs}"
    );
    assert_eq!(
        global_allocs, 0,
        "Expected 0 global heap allocations across 32 active DecodeReplayCache steps, got {global_allocs}"
    );
}

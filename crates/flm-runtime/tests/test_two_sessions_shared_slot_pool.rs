// verification-level: V5
//! Acceptance test for L80.D.9: two sessions sharing a `SlotPool` with alternating decode steps
//!
//! asserting resolved `expert_to_slot` matches pool contents on every step.
#![cfg(test)]

use std::sync::Arc;

use flm_common::{ExpertId, GenerationConfig, LayerIdx};
use flm_engine::{Engine, SessionState, decode_step};
use flm_model::{ModelConfig, model::Model};
use flm_stream::{
    DEVICE_LUT_MISS_BIT, DEVICE_LUT_SLOT_MASK, Residency, ResidencyManager, SlotId, SlotPool,
    StreamOptions, VulkanSlotPool,
};
use flm_tokenizer::BpeTokenizer;
use gpu_compute::{ComputeDevice, vulkan::Context};

fn assert_expert_to_slot_matches_pool(
    session: &SessionState,
    pool: &Arc<dyn SlotPool>,
    expected_data: &[((LayerIdx, ExpertId), Vec<u8>)],
) {
    let residency = session
        .residency()
        .expect("residency manager must be attached to session");
    let slot_bytes = pool.slot_bytes();
    let mut read_buf = vec![0u8; slot_bytes];

    // Assert every resident expert mapped in ResidencyManager matches slot pool contents
    for &((layer, expert), ref expected) in expected_data {
        if let Residency::Resident(slot_id) = residency.peek(layer, expert) {
            pool.read_slot(slot_id, &mut read_buf)
                .expect("reading mapped slot from shared pool must succeed");
            assert_eq!(
                &read_buf, expected,
                "Slot {slot_id:?} contents for expert ({layer:?}, {expert:?}) in shared slot pool must match expected data"
            );
        }
    }

    // Assert device-side DeviceResidencyLut matches slot pool contents
    let lut = residency.device_lut();
    let lut_slice = lut.as_slice();
    let stride = lut.stride();
    for &((layer, expert), ref expected) in expected_data {
        let idx = layer.get() * stride + expert.get();
        if let Some(&entry) = lut_slice.get(idx)
            && (entry & DEVICE_LUT_MISS_BIT) == 0
        {
            let slot_id = SlotId::new((entry & DEVICE_LUT_SLOT_MASK) as usize);
            pool.read_slot(slot_id, &mut read_buf)
                .expect("reading slot resolved from device LUT must succeed");
            assert_eq!(
                &read_buf, expected,
                "Device LUT mapped slot {slot_id:?} contents must match expected data"
            );
        }
    }
}

#[test]
fn test_two_sessions_shared_slot_pool() {
    let _guard = flm_testkit::gpu::serial_guard();
    let Ok(ctx) = Context::new() else {
        flm_testkit::warn_no_gpu();
        return;
    };
    let ctx: Arc<dyn ComputeDevice> = Arc::new(ctx);

    let spec = flm_testkit::TinyModelSpec {
        num_layers: 2,
        num_experts: 4,
        hidden_size: 64,
        intermediate_size: 128,
        group_size: 64,
        vocab_size: 256,
    };
    let config = ModelConfig::from_json_str(&spec.config_json_string())
        .expect("TinyModelSpec config must parse");

    let model = Arc::new(Model::zeros(Arc::clone(&ctx), &config));
    let slot_bytes = model.expert_bundle_bytes();
    let num_slots = 8;
    let pool: Arc<dyn SlotPool> =
        Arc::new(VulkanSlotPool::new_host(num_slots, slot_bytes).expect("create host SlotPool"));

    // Populate distinct, deterministic expert payload signatures
    let mut expert_expected_data: Vec<((LayerIdx, ExpertId), Vec<u8>)> = Vec::new();
    let mut slot_counter = 0usize;
    for l in 0..config.num_hidden_layers {
        for e in 0..config.num_experts {
            let layer_idx = LayerIdx::new(l);
            let expert_id = ExpertId::new(e);
            let mut data = vec![0u8; slot_bytes];
            let tag = ((match u32::try_from(l).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            }) << 16)
                | (match u32::try_from(e).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                });
            for (i, byte) in data.iter_mut().enumerate() {
                *byte = ((tag
                    .wrapping_mul(31)
                    .wrapping_add(match u32::try_from(i).as_ref() {
                        Ok(&val) => val,
                        Err(_overflow) => 0,
                    }))
                    & 0xFF) as u8;
            }
            let slot_id = SlotId::new(slot_counter % num_slots);
            slot_counter = slot_counter.saturating_add(1);
            pool.write_slot(slot_id, &data)
                .expect("write distinct expert data to slot");
            expert_expected_data.push(((layer_idx, expert_id), data));
        }
    }

    let tokenizer = Arc::new(BpeTokenizer::dummy());
    let mut stream_opts = StreamOptions::default();
    stream_opts.set_explicit_slots(num_slots);

    let engine = Engine::with_stream_options(
        Arc::clone(&model),
        tokenizer,
        GenerationConfig::default(),
        stream_opts,
    )
    .expect("engine construction must succeed")
    .with_slot_pool(Arc::clone(&pool));

    // Create two sessions sharing the same engine slot pool
    let mut session_a = engine.create_session().expect("create session A");
    let mut session_b = engine.create_session().expect("create session B");

    // Verify both sessions reference the exact same underlying Arc<dyn SlotPool>
    assert!(
        Arc::ptr_eq(
            session_a.slot_pool.as_ref().expect("session A slot pool"),
            session_b.slot_pool.as_ref().expect("session B slot pool"),
        ),
        "Session A and Session B must share the engine-level SlotPool instance"
    );

    // Initialize topologies and residency maps for each session
    let mut residency_a = ResidencyManager::new_with_topology(num_slots, &[4, 4]);
    let mut residency_b = ResidencyManager::new_with_topology(num_slots, &[4, 4]);
    for (i, &((layer, expert), _)) in expert_expected_data.iter().enumerate() {
        let slot_id = SlotId::new(i % num_slots);
        residency_a.mark_resident(layer, expert, slot_id);
        residency_b.mark_resident(layer, expert, slot_id);
    }

    session_a = session_a.with_residency(residency_a);
    session_b = session_b.with_residency(residency_b);

    session_a
        .ensure_gpu_state(&model)
        .expect("GPU decode state must initialize for session A");
    session_b
        .ensure_gpu_state(&model)
        .expect("GPU decode state must initialize for session B");

    let mut out_logits_a = vec![0.0f32; config.vocab_size];
    let mut out_logits_b = vec![0.0f32; config.vocab_size];

    // Alternate decode steps between Session A and Session B
    // Assert resolved expert_to_slot matches pool contents on every step
    for step in 0u32..8u32 {
        // Step on Session A
        let token_a = 10 + step * 2;
        decode_step(&model, token_a, &mut session_a, &mut out_logits_a)
            .expect("Session A decode step must succeed");
        assert_expert_to_slot_matches_pool(&session_a, &pool, &expert_expected_data);

        // Step on Session B
        let token_b = 20 + step * 2;
        decode_step(&model, token_b, &mut session_b, &mut out_logits_b)
            .expect("Session B decode step must succeed");
        assert_expert_to_slot_matches_pool(&session_b, &pool, &expert_expected_data);
    }

    // Modify a slot in Session A to simulate dynamic slot eviction / re-admission
    let remap_layer = LayerIdx::new(0);
    let remap_expert = ExpertId::new(1);
    let remap_slot = SlotId::new(5);
    let mut remapped_data = vec![0u8; slot_bytes];
    remapped_data.fill(0xDE);
    pool.write_slot(remap_slot, &remapped_data)
        .expect("write remapped expert slot");

    if let Some(res) = session_a.residency_mut() {
        res.mark_resident(remap_layer, remap_expert, remap_slot);
    }

    decode_step(&model, 99, &mut session_a, &mut out_logits_a)
        .expect("Session A decode step after remapping must succeed");

    let mut check_buf = vec![0u8; slot_bytes];
    pool.read_slot(remap_slot, &mut check_buf)
        .expect("read remapped slot");
    assert_eq!(
        check_buf, remapped_data,
        "Shared slot pool must match updated expert_to_slot mapping"
    );
}

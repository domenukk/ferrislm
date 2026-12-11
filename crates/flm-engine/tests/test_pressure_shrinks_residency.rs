// verification-level: V5
//! Integration test for `L75.G.2`: Memory pressure shrinks `ResidencyManager` and `SlotPool::admitted`
//! to the exact value planned by `flm_common::policy::plan` within one decode step, preserves identical
//! greedy tokens and logits, and restores baseline capacity after `PRESSURE_RECOVERY_MS` of `Normal`.
#![cfg(test)]

use std::sync::Arc;

use flm_common::{
    GenerationConfig,
    policy::{
        ComputeProfile, DeviceLimits, DeviceProfile, GIB_BYTES, MemoryArchitecture, MemoryConfig,
        MemoryPressure, MemoryProfile, PRESSURE_RECOVERY_MS, SessionShape, StorageProfile,
        ThermalProfile, plan_with_config,
    },
};
use flm_engine::{Engine, StreamOptions, decode_step, sample_greedy};
use flm_model::{ModelConfig, model::Model};
use flm_stream::SlotSizingPolicy;
use flm_testkit::TinyModelSpec;
use flm_tokenizer::{BpeTokenizer, Tokenizer};
use gpu_compute::{ComputeDevice, vulkan::Context};

const BASE_SLOTS: usize = 32;

fn stream_options_with_slots(slots: usize) -> StreamOptions {
    StreamOptions {
        slots,
        slot_sizing: SlotSizingPolicy::Explicit,
        ..StreamOptions::default()
    }
}

fn plan(
    profile: &DeviceProfile,
    spec: &flm_common::ModelSpec,
    shape: &SessionShape,
) -> flm_common::ExecutionPolicy {
    plan_with_config(profile, spec, shape, &MemoryConfig::default())
        .expect("plan_with_config must succeed in test")
}

fn build_test_device_profile(model: &Model, pressure: MemoryPressure) -> DeviceProfile {
    let shape = SessionShape::default();
    let floor = flm_common::policy::compute_feasibility_floor(model.spec(), &shape, 4);
    let bundle_bytes = model.expert_bundle_bytes() as u64;
    // Size the usable memory budget so Normal plans >= BASE_SLOTS and Critical shrinks to a smaller planned cap.
    let usable_target = floor
        .total_floor_bytes
        .saturating_add(bundle_bytes.saturating_mul(24));
    let total_ram_bytes = usable_target.saturating_mul(2).max(2 * GIB_BYTES);
    let reserve = flm_common::policy::default_host_reserve_bytes(total_ram_bytes);
    let available_budget_bytes = usable_target.saturating_add(reserve);
    DeviceProfile {
        memory: MemoryProfile {
            total_ram_bytes,
            available_budget_bytes,
            device_local_budget_bytes: available_budget_bytes,
            pressure,
            architecture: MemoryArchitecture::Discrete,
            reclaimable_breakdown: None,
        },
        storage: StorageProfile::default(),
        compute: ComputeProfile::default(),
        limits: DeviceLimits::default(),
        thermal: ThermalProfile::default(),
    }
}

#[test]
fn test_pressure_shrinks_residency_and_restores_after_recovery_window() {
    let device: Arc<dyn ComputeDevice> = match Context::new() {
        Ok(ctx) => Arc::new(ctx),
        Err(err) => {
            tracing::warn!("Vulkan device unavailable ({err}); skipping test");
            return;
        }
    };
    let spec = TinyModelSpec {
        num_experts: 16,
        ..TinyModelSpec::default()
    };
    let mut config = ModelConfig::from_json_str(&spec.config_json_string())
        .expect("TinyModelSpec config JSON must parse");
    config.num_experts_per_tok = 4;
    let model = Arc::new(Model::zeros(Arc::clone(&device), &config));
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(BpeTokenizer::dummy());
    let stream_options = stream_options_with_slots(BASE_SLOTS);
    let engine = Engine::with_stream_options(
        Arc::clone(&model),
        tokenizer,
        GenerationConfig::default(),
        stream_options,
    )
    .expect("engine construction must succeed");

    // 1. Baseline unpressured run: collect greedy tokens and logits across 4 decode steps.
    let mut unpressured_session = engine
        .create_session()
        .expect("unpressured session creation must succeed");
    unpressured_session.force_cpu = true;
    let mut unpressured_tokens = Vec::with_capacity(4);
    let mut unpressured_logits = Vec::with_capacity(4);
    let mut tok = 1u32;
    for _ in 0..4 {
        let mut logits = vec![0.0f32; config.vocab_size];
        decode_step(&model, tok, &mut unpressured_session, &mut logits)
            .expect("unpressured decode_step must succeed");
        tok = sample_greedy(&logits).expect("greedy sample must succeed");
        unpressured_tokens.push(tok);
        unpressured_logits.push(logits);
    }

    // 2. Pressured run on a fresh session with a dedicated SlotPool so we can inspect SlotPool::admitted.
    let slot_bytes = model.expert_bundle_bytes();
    let pool: Arc<dyn flm_stream::SlotPool> = Arc::new(
        flm_stream::VulkanSlotPool::new_host(BASE_SLOTS, slot_bytes)
            .expect("host slot pool allocation must succeed"),
    );
    let layer_counts: Vec<usize> = model
        .layers
        .iter()
        .map(|layer| match &layer.mlp {
            flm_model::model::MlpModule::Moe(moe) => moe.experts.len(),
            flm_model::model::MlpModule::Dense(_) => 0,
        })
        .collect();
    let mut residency = flm_stream::ResidencyManager::new_with_topology(BASE_SLOTS, &layer_counts);
    let mut next_slot = 0usize;
    for (layer_idx, layer) in model.layers.iter().enumerate() {
        if let flm_model::model::MlpModule::Moe(moe) = &layer.mlp {
            for (expert_idx, expert) in moe.experts.iter().enumerate() {
                if next_slot < BASE_SLOTS {
                    let slot_id = flm_common::SlotId::new(next_slot);
                    next_slot += 1;
                    let written = pool
                        .write_slot_bundle(slot_id, &expert.as_bundle_ref())
                        .expect("writing bundle to slot pool must succeed");
                    assert!(written > 0);
                    residency.mark_resident(
                        flm_common::LayerIdx::new(layer_idx),
                        flm_common::ExpertId::new(expert_idx),
                        slot_id,
                    );
                }
            }
        }
    }

    let base_profile = build_test_device_profile(&model, MemoryPressure::Normal);
    let critical_profile = build_test_device_profile(&model, MemoryPressure::Critical);
    let expected_critical_slots = plan(&critical_profile, model.spec(), &SessionShape::default())
        .slots
        .count();
    assert!(
        expected_critical_slots < BASE_SLOTS,
        "planned critical slots ({expected_critical_slots}) must be strictly less than base slots ({BASE_SLOTS})"
    );

    let coord = flm_stream::PrefetchCoordinator::with_optional_io(
        residency.clone(),
        None,
        Arc::clone(&pool),
        &stream_options_with_slots(BASE_SLOTS),
    );
    let mut pressured_session = engine
        .create_session()
        .expect("pressured session creation must succeed");
    pressured_session.force_cpu = true;
    pressured_session.set_slot_pool(Arc::clone(&pool));
    pressured_session.set_residency(residency);
    pressured_session.set_coordinator(coord);
    pressured_session.set_memory_pressure_profile(base_profile);

    assert_eq!(pool.admitted(), BASE_SLOTS);

    // Step 0 under Normal pressure: admitted stays at BASE_SLOTS.
    let mut logits0 = vec![0.0f32; config.vocab_size];
    decode_step(&model, 1u32, &mut pressured_session, &mut logits0)
        .expect("step 0 decode must succeed");
    assert_eq!(pool.admitted(), BASE_SLOTS);
    let tok0 = sample_greedy(&logits0).expect("greedy sample 0 must succeed");
    assert_eq!(tok0, unpressured_tokens[0]);
    assert_eq!(logits0, unpressured_logits[0]);

    // Inject Critical pressure before step 1: SlotPool::admitted must drop to expected_critical_slots within ONE decode step.
    pressured_session.set_memory_pressure(MemoryPressure::Critical, 100);
    let mut logits1 = vec![0.0f32; config.vocab_size];
    decode_step(&model, tok0, &mut pressured_session, &mut logits1)
        .expect("step 1 decode under Critical pressure must succeed");
    assert_eq!(
        pool.admitted(),
        expected_critical_slots,
        "SlotPool::admitted() must drop to planned value within one decode step"
    );
    let tok1 = sample_greedy(&logits1).expect("greedy sample 1 must succeed");
    assert_eq!(tok1, unpressured_tokens[1]);
    assert_eq!(logits1, unpressured_logits[1]);

    // Transition back to Normal at t = 1_000 ms, then decode at t = 1_000 + PRESSURE_RECOVERY_MS - 1 (before hysteresis window expires).
    pressured_session.set_memory_pressure(MemoryPressure::Normal, 1_000);
    pressured_session.advance_memory_pressure_clock(1_000 + PRESSURE_RECOVERY_MS - 1);
    let mut logits2 = vec![0.0f32; config.vocab_size];
    decode_step(&model, tok1, &mut pressured_session, &mut logits2)
        .expect("step 2 decode during recovery hysteresis must succeed");
    assert_eq!(
        pool.admitted(),
        expected_critical_slots,
        "SlotPool::admitted() must remain shrunk before PRESSURE_RECOVERY_MS has elapsed"
    );
    let tok2 = sample_greedy(&logits2).expect("greedy sample 2 must succeed");
    assert_eq!(tok2, unpressured_tokens[2]);
    assert_eq!(logits2, unpressured_logits[2]);

    // Advance clock past PRESSURE_RECOVERY_MS (t = 1_000 + PRESSURE_RECOVERY_MS) and run step 3:
    // SlotPool::admitted must restore back to BASE_SLOTS.
    pressured_session.advance_memory_pressure_clock(1_000 + PRESSURE_RECOVERY_MS);
    let mut logits3 = vec![0.0f32; config.vocab_size];
    decode_step(&model, tok2, &mut pressured_session, &mut logits3)
        .expect("step 3 decode after PRESSURE_RECOVERY_MS must succeed");
    assert_eq!(
        pool.admitted(),
        BASE_SLOTS,
        "SlotPool::admitted() must restore to BASE_SLOTS after PRESSURE_RECOVERY_MS of Normal"
    );
    let tok3 = sample_greedy(&logits3).expect("greedy sample 3 must succeed");
    assert_eq!(tok3, unpressured_tokens[3]);
    assert_eq!(logits3, unpressured_logits[3]);
}

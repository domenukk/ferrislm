// verification-level: V5
//! Acceptance test for L80.C.2: Memory pressure end-to-end through `LocalBackend`.
//!
//! Asserts that:
//! 1. `WorkerCommand::MemoryPressure(Critical)` through `LocalBackend` drops `SlotPool::admitted`
//!    within one decode step.
//! 2. `SlotPool::admitted` restores back to base capacity after `PRESSURE_RECOVERY_MS`.
#![cfg(test)]

use std::sync::Arc;

use flm_common::{
    GenerationConfig, SlotId,
    policy::{PRESSURE_RECOVERY_MS, plan_with_config},
};
use flm_engine::Engine;
use flm_model::{Model, ModelConfig};
use flm_runtime::{
    GenerateRequest, LocalBackend, MemoryPressure, RuntimeOptions, TokenEvent, WorkerCommand,
};
use flm_stream::{SlotPool, StreamOptions, VulkanSlotPool};
use flm_tokenizer::BpeTokenizer;

const BASE_SLOTS: usize = 32;

fn test_model_config() -> Result<ModelConfig, Box<dyn std::error::Error>> {
    let spec = flm_testkit::tiny_model::TinyModelSpec {
        num_layers: 2,
        num_experts: 16,
        hidden_size: 64,
        intermediate_size: 128,
        group_size: 64,
        vocab_size: 1024,
    };
    let json_str = spec.config_json_string();
    let config = ModelConfig::from_json_str(&json_str)?;
    Ok(config)
}

#[tokio::test]
async fn test_pressure_end_to_end() -> Result<(), Box<dyn std::error::Error>> {
    let context: Arc<dyn gpu_compute::ComputeDevice> = match gpu_compute::vulkan::Context::new() {
        Ok(ctx) => Arc::new(ctx),
        Err(err) => {
            tracing::warn!(error = %err, "Vulkan compute context initialization failed");
            assert!(
                !flm_testkit::gpu::require_gpu_env(),
                "Vulkan compute context is required but failed to initialize"
            );
            flm_testkit::gpu::warn_no_gpu();
            return Ok(());
        }
    };

    let config = test_model_config()?;
    let model = Arc::new(Model::zeros(Arc::clone(&context), &config));
    let tokenizer = Arc::new(BpeTokenizer::dummy());

    let slot_bytes = model.expert_bundle_bytes();
    let pool: Arc<dyn SlotPool> = Arc::new(VulkanSlotPool::new_host(BASE_SLOTS, slot_bytes)?);

    // Populate slot pool with dummy expert bundles
    let mut next_slot = 0usize;
    for layer in &model.layers {
        if let flm_model::model::MlpModule::Moe(moe) = &layer.mlp {
            for expert in &moe.experts {
                if next_slot < BASE_SLOTS {
                    let slot_id = SlotId::new(next_slot);
                    next_slot += 1;
                    let written = pool.write_slot_bundle(slot_id, &expert.as_bundle_ref())?;
                    assert!(written > 0);
                }
            }
        }
    }

    let mut stream_opts = StreamOptions::default();
    stream_opts.set_explicit_slots(BASE_SLOTS);

    let mut engine = Engine::with_stream_options(
        Arc::clone(&model),
        tokenizer,
        GenerationConfig::default(),
        stream_opts,
    )?
    .with_slot_pool(Arc::clone(&pool));
    engine.force_cpu = true;

    let backend = LocalBackend::from_engine(Arc::new(engine), RuntimeOptions::default())?;

    // Verify baseline capacity
    let active_pool = backend
        .engine()
        .slot_pool()
        .cloned()
        .expect("slot pool must be attached");
    assert_eq!(active_pool.admitted(), BASE_SLOTS);

    // Compute expected slots under Critical pressure
    let critical_profile = flm_common::policy::DeviceProfile {
        memory: flm_common::policy::MemoryProfile {
            total_ram_bytes: 16 * flm_common::policy::GIB_BYTES,
            available_budget_bytes: 16 * flm_common::policy::GIB_BYTES,
            device_local_budget_bytes: 16 * flm_common::policy::GIB_BYTES,
            pressure: flm_common::MemoryPressure::Critical,
            architecture: flm_common::policy::MemoryArchitecture::Discrete,
            reclaimable_breakdown: None,
        },
        storage: flm_common::policy::StorageProfile::default(),
        compute: flm_common::policy::ComputeProfile::default(),
        limits: flm_common::policy::DeviceLimits::default(),
        thermal: flm_common::policy::ThermalProfile::default(),
    };
    let critical_slots = plan_with_config(
        &critical_profile,
        model.spec(),
        &flm_common::policy::SessionShape::default(),
        &flm_common::policy::MemoryConfig::default(),
    )?
    .slots
    .count();
    assert!(
        critical_slots < BASE_SLOTS,
        "planned critical slots ({critical_slots}) must be less than BASE_SLOTS ({BASE_SLOTS})"
    );

    // 1. Submit generation request
    let req = GenerateRequest {
        prompt: Some("Testing memory pressure end to end".to_owned()),
        max_tokens: Some(5),
        greedy: true,
        ..GenerateRequest::default()
    };
    let mut handle = backend.submit(req)?;

    // Read first event (e.g. Accepted or first Delta)
    let first_ev = handle.recv().await;
    assert!(first_ev.is_some());

    // Send WorkerCommand::MemoryPressure(Critical) through LocalBackend
    backend.send_command(WorkerCommand::MemoryPressure(MemoryPressure::Critical))?;

    // Read next token delta: within this decode step, SlotPool::admitted must drop to planned critical slots
    while let Some(ev) = handle.recv().await {
        if matches!(ev, TokenEvent::Delta { .. }) {
            break;
        }
    }
    assert_eq!(
        active_pool.admitted(),
        critical_slots,
        "SlotPool::admitted() must drop to critical planned capacity within one decode step"
    );

    // 2. Transition back to Normal pressure
    backend.send_command(WorkerCommand::MemoryPressure(MemoryPressure::Normal))?;

    let normal_since = backend
        .engine()
        .memory_pressure_normal_since_ms()
        .expect("normal_since_ms must be recorded on transition to Normal");

    // Before PRESSURE_RECOVERY_MS: admitted must stay at critical_slots
    backend
        .engine()
        .advance_memory_pressure_clock(normal_since + PRESSURE_RECOVERY_MS - 1);
    let slots_before = backend
        .engine()
        .step_memory_pressure_at(normal_since + PRESSURE_RECOVERY_MS - 1);
    assert_eq!(slots_before, critical_slots);
    assert_eq!(
        active_pool.admitted(),
        critical_slots,
        "SlotPool::admitted() must stay shrunk before PRESSURE_RECOVERY_MS expires"
    );

    // After PRESSURE_RECOVERY_MS: admitted must restore to BASE_SLOTS
    backend
        .engine()
        .advance_memory_pressure_clock(normal_since + PRESSURE_RECOVERY_MS);
    let slots_after = backend
        .engine()
        .step_memory_pressure_at(normal_since + PRESSURE_RECOVERY_MS);
    assert_eq!(slots_after, BASE_SLOTS);
    assert_eq!(
        active_pool.admitted(),
        BASE_SLOTS,
        "SlotPool::admitted() must restore to BASE_SLOTS after PRESSURE_RECOVERY_MS"
    );

    Ok(())
}

// verification-level: V5
//! Agentic and concurrent multi-session MoE residency validation (`L76.E.4`).
//!
//! Verifies:
//! 1. `ResidencyGate::can_interleave` enforces slot-budget gating across concurrent sessions.
//! 2. `CsrExpertBuckets` buckets expert assignments deterministically for chunked prefill.
//! 3. `SessionRegistry::register_yield` tracks tool-call suspension windows cleanly.
//! 4. `SlotPool::mutation_epoch` increments when expert slots are mutated and detects stale bindings.
#![cfg(test)]

use std::{sync::Arc, time::Duration};

use flm_engine::{Engine, SessionState, prefill::ChunkedPrefill};
use flm_model::ModelConfig;
use flm_runtime::{
    PressurePolicyConfig, ResidencyGate, RuntimeOptions, Scheduling, SessionId, SessionRegistry,
    ThermalState,
};
use flm_stream::{ResidencyManager, SlotId, SlotPool, StreamOptions, VulkanSlotPool};
use flm_tokenizer::BpeTokenizer;
use gpu_compute::ComputeDevice;

const TEST_NUM_LAYERS: usize = 2;
const TEST_NUM_EXPERTS: usize = 8;
const TEST_HIDDEN_SIZE: usize = 64;
const TEST_INTERMEDIATE_SIZE: usize = 128;
const TEST_GROUP_SIZE: usize = 64;
const TEST_VOCAB_SIZE: usize = 512;
const TEST_SAFETY_MARGIN: usize = 2;
const TEST_MAX_SESSIONS: usize = 4;
const TEST_QUANTUM_TOKENS: usize = 4;
const TEST_NUM_SLOTS: usize = 16;
const TEST_EXPECTED_IDLE_MS: u64 = 50;
const TEST_MUTATION_BYTE: u8 = 0x5A;
const TEST_CSR_NUM_TOKENS: usize = 3;
const TEST_CSR_TOP_K: usize = 2;

fn test_model_config() -> ModelConfig {
    let spec = flm_testkit::tiny_model::TinyModelSpec {
        num_layers: TEST_NUM_LAYERS,
        num_experts: TEST_NUM_EXPERTS,
        hidden_size: TEST_HIDDEN_SIZE,
        intermediate_size: TEST_INTERMEDIATE_SIZE,
        group_size: TEST_GROUP_SIZE,
        vocab_size: TEST_VOCAB_SIZE,
    };
    let json_str = spec.config_json_string();
    ModelConfig::from_json_str(&json_str).expect("valid tiny model config")
}

#[test]
fn test_concurrent_agent_and_chat_moe_coherence() {
    let context = match gpu_compute::vulkan::Context::new() {
        Ok(ctx) => Arc::new(ctx),
        Err(err) => {
            assert!(
                !flm_testkit::gpu::require_gpu_env(),
                "Vulkan compute context is required but failed to initialize: {err}"
            );
            flm_testkit::gpu::warn_no_gpu();
            return;
        }
    };
    let compute_dev: Arc<dyn ComputeDevice> = Arc::<gpu_compute::vulkan::Context>::clone(&context);
    let config = test_model_config();
    let tokenizer = Arc::new(BpeTokenizer::dummy());
    let engine = Arc::new(
        Engine::with_dummy(compute_dev, &config, tokenizer).expect("dummy engine initialization"),
    );

    // 1. Verify ResidencyGate::can_interleave under nominal vs critical pressure
    let options = RuntimeOptions {
        scheduling: Scheduling::RoundRobin {
            quantum_tokens: TEST_QUANTUM_TOKENS,
        },
        pressure_policy: PressurePolicyConfig {
            safety_margin: TEST_SAFETY_MARGIN,
            ..PressurePolicyConfig::default()
        },
        max_sessions: Some(TEST_MAX_SESSIONS),
        ..RuntimeOptions::default()
    };

    assert!(
        ResidencyGate::can_interleave(&engine, &options, ThermalState::Nominal, 1),
        "ResidencyGate must allow interleaving when active sessions are below max_sessions under Nominal thermal state"
    );
    assert!(
        !ResidencyGate::can_interleave(&engine, &options, ThermalState::Nominal, TEST_MAX_SESSIONS),
        "ResidencyGate must reject interleaving when active sessions reach max_sessions"
    );
    assert!(
        !ResidencyGate::can_interleave(&engine, &options, ThermalState::Critical, 1),
        "ResidencyGate must reject interleaving under Critical thermal pressure"
    );

    // 2. Verify CsrExpertBuckets deterministic bucketing across token-expert assignments
    let top_k_indices: [u32; 6] = [0, 2, 2, 5, 0, 5];
    let buckets = ChunkedPrefill::build_csr_expert_buckets(
        &top_k_indices,
        TEST_CSR_NUM_TOKENS,
        TEST_CSR_TOP_K,
        TEST_NUM_EXPERTS,
    );
    assert_eq!(
        buckets.active_expert_count(),
        3,
        "CsrExpertBuckets must identify 3 unique active experts (0, 2, 5)"
    );

    // 3. Verify SessionRegistry yield recording for agentic tool-call suspension
    let mut registry = SessionRegistry::new(TEST_MAX_SESSIONS, Duration::from_mins(1));
    let agent_session_id = SessionId::new("agent-session-1");
    registry.insert_or_update(
        &agent_session_id,
        SessionState::from_config(&config),
        Vec::new(),
    );
    registry.register_yield(
        &agent_session_id,
        Some(Duration::from_millis(TEST_EXPECTED_IDLE_MS)),
    );
    assert!(
        registry.is_yielding(&agent_session_id),
        "SessionRegistry must report agent session as yielding during tool gap"
    );
    registry.clear_yield(&agent_session_id);
    assert!(
        !registry.is_yielding(&agent_session_id),
        "SessionRegistry must clear yield state once agent session resumes"
    );

    // 4. Verify SlotPool::mutation_epoch tracking across concurrent session snapshots
    let stream_options = StreamOptions {
        slots: TEST_NUM_SLOTS,
        ..StreamOptions::default()
    };
    let slot_pool =
        VulkanSlotPool::from_options(context.as_ref(), &stream_options).expect("vulkan slot pool");
    let initial_epoch = slot_pool.mutation_epoch();
    let slot_bytes = slot_pool.slot_bytes();
    let slot_pool_arc: Arc<dyn SlotPool> = Arc::new(slot_pool);

    let session_state = SessionState::from_config(&config)
        .with_slot_pool(Arc::clone(&slot_pool_arc))
        .with_residency(ResidencyManager::new(TEST_NUM_SLOTS));
    let snapshot = session_state.snapshot();
    assert_eq!(
        snapshot.snapshot_epoch, initial_epoch,
        "Session snapshot must capture current SlotPool mutation_epoch"
    );

    // Mutate slot 0 (simulating another session paging an expert into the shared pool)
    let payload = vec![TEST_MUTATION_BYTE; slot_bytes];
    slot_pool_arc
        .write_slot(SlotId::new(0), &payload)
        .expect("write_slot succeeds");

    let new_epoch = slot_pool_arc.mutation_epoch();
    assert!(
        new_epoch > initial_epoch,
        "SlotPool::mutation_epoch() must advance after expert slot write ({new_epoch} > {initial_epoch})"
    );
}

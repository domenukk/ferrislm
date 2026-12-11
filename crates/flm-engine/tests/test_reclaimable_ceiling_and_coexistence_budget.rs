// verification-level: V5
//! Live zero-reload `SlotPool` and `ResidencyManager::resize_pool_to_budget` integration test (`L115.E.2`).
#![cfg(test)]

use std::sync::Arc;

use flm_common::{
    ExpertId, LayerIdx, ReclaimableMemoryBreakdown,
    policy::{
        ComputeProfile, DeviceLimits, DeviceProfile, MemoryArchitecture, MemoryPressure,
        MemoryProfile, StorageProfile, ThermalProfile,
    },
};
use flm_config::{ByteSize, GIB_BYTES, MemoryCoexistenceMode, MemoryConfig};
use flm_engine::{Engine, SessionState, decode_step, prefill};
use flm_model::{ModelConfig, model::Model};
use flm_stream::ResidencyManager;
use flm_testkit::TinyModelSpec;
use gpu_compute::{ComputeDevice, vulkan::Context};

fn build_desktop_profile() -> DeviceProfile {
    let total = 32 * GIB_BYTES;
    let instant_avail = 5 * GIB_BYTES;
    let wired = 4 * GIB_BYTES;
    let peer_anon = 16 * GIB_BYTES;
    let breakdown = ReclaimableMemoryBreakdown::new(total, instant_avail, wired, peer_anon);
    DeviceProfile {
        memory: MemoryProfile {
            total_ram_bytes: total,
            available_budget_bytes: instant_avail,
            device_local_budget_bytes: 24 * GIB_BYTES,
            pressure: MemoryPressure::Normal,
            architecture: MemoryArchitecture::Unified,
            reclaimable_breakdown: Some(breakdown),
        },
        storage: StorageProfile::default(),
        compute: ComputeProfile::default(),
        thermal: ThermalProfile::default(),
        limits: DeviceLimits {
            max_storage_buffer_range: 4 * GIB_BYTES,
            max_buffer_size: 4 * GIB_BYTES,
            ..DeviceLimits::default()
        },
    }
}

fn seed_quant_linear(proj: &mut flm_model::QuantLinear, mut state: u64) {
    let w_q: Vec<u32> = (0..proj.w_q.len())
        .map(|_idx| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            (state >> 32) as u32
        })
        .collect();
    let scales = proj.scales.as_slice().to_vec();
    let biases = proj.biases.as_slice().to_vec();
    *proj = flm_model::QuantLinear::new(
        proj.in_features,
        proj.out_features,
        proj.group_size,
        w_q,
        scales,
        biases,
    );
}

#[test]
fn test_live_in_session_slot_pool_expansion_and_contraction_without_engine_reload() {
    let device: Arc<dyn ComputeDevice> = Arc::new(Context::new().expect("Vulkan context"));
    let spec = TinyModelSpec {
        num_experts: 16,
        ..Default::default()
    };
    let mut config = ModelConfig::from_json_str(&spec.config_json_string())
        .expect("TinyModelSpec config JSON must parse");
    config.num_experts_per_tok = 2;
    config.max_position_embeddings = 512;

    let mut model = Model::zeros(device, &config);
    seed_quant_linear(&mut model.word_embeddings, 0x115E_0001);
    seed_quant_linear(&mut model.lm_head, 0x115E_0002);

    let mut residency = ResidencyManager::new_with_topology(64, &[16, 16]);
    residency.mark_resident(
        LayerIdx::new(0),
        ExpertId::new(0),
        flm_common::SlotId::new(0),
    );

    let policy = flm_engine::stream_init::derive_policy_for_model(
        &model,
        MemoryPressure::Normal,
        &MemoryConfig::default(),
    )
    .expect("derive policy");

    let mut engine = Engine {
        model: Arc::new(model),
        tokenizer: Arc::new(flm_tokenizer::BpeTokenizer::dummy()),
        default_gen_config: flm_common::GenerationConfig::default(),
        stream_options: flm_stream::StreamOptions::default(),
        slot_pool: None,
        io_pool: None,
        residency_template: Some(residency.clone()),
        shared_residency: Some(Arc::new(std::sync::RwLock::new(residency.clone()))),
        live_residency: std::sync::Mutex::new(Some(residency)),
        is_fully_resident: false,
        oracle: None,
        force_cpu: false,
        prefill_chunk_size: flm_engine::PrefillChunkSize::default(),
        memory_controller: std::sync::Mutex::new(
            flm_engine::memory_pressure::EngineMemoryPressureController::new()
                .with_profile(build_desktop_profile()),
        ),
        policy,
    };

    let mut state = SessionState::for_model(&engine.model);
    let mut prefill_logits = vec![0.0_f32; config.vocab_size];
    prefill(
        &engine.model,
        &[1, 2, 3, 4],
        &mut state,
        None,
        &mut prefill_logits,
    )
    .expect("initial prefill");
    assert_eq!(prefill_logits.len(), config.vocab_size);
    assert_eq!(state.step, 4);

    // 1. Start in BalancedAuto
    let balanced_cfg = MemoryConfig {
        mode: Some(MemoryCoexistenceMode::BalancedAuto),
        host_reserve_bytes: Some(ByteSize::gib(4)),
        ..MemoryConfig::default()
    };
    let balanced_budget = engine
        .apply_live_memory_config(&balanced_cfg)
        .expect("apply BalancedAuto");
    let balanced_slots = engine
        .residency_template
        .as_ref()
        .expect("residency")
        .num_slots();

    // 2. Expand in-session: BalancedAuto -> MaxPerformance
    let max_perf_cfg = MemoryConfig {
        mode: Some(MemoryCoexistenceMode::MaxPerformance),
        host_reserve_bytes: Some(ByteSize::gib(4)),
        ..MemoryConfig::default()
    };
    let max_perf_budget = engine
        .apply_live_memory_config(&max_perf_cfg)
        .expect("apply MaxPerformance");
    let max_perf_slots = engine
        .residency_template
        .as_ref()
        .expect("residency")
        .num_slots();
    assert!(
        max_perf_budget.usable_pool_bytes > balanced_budget.usable_pool_bytes,
        "MaxPerformance usable_pool_bytes ({}) must exceed BalancedAuto ({})",
        max_perf_budget.usable_pool_bytes,
        balanced_budget.usable_pool_bytes
    );
    assert!(
        max_perf_slots > balanced_slots,
        "MaxPerformance slots ({max_perf_slots}) must expand beyond BalancedAuto ({balanced_slots})"
    );

    // 3. Contract in-session: BalancedAuto -> CoexistFriendly with max_total_bytes = 4 GiB
    let coexist_cfg = MemoryConfig {
        mode: Some(MemoryCoexistenceMode::CoexistFriendly),
        max_total_bytes: Some(ByteSize::gib(4)),
        ..MemoryConfig::default()
    };
    let coexist_budget = engine
        .apply_live_memory_config(&coexist_cfg)
        .expect("apply CoexistFriendly 4 GiB");
    let coexist_slots = engine
        .residency_template
        .as_ref()
        .expect("residency")
        .num_slots();
    assert_eq!(coexist_budget.usable_pool_bytes, 4 * GIB_BYTES);
    assert!(
        coexist_slots < balanced_slots,
        "CoexistFriendly 4 GiB slots ({coexist_slots}) must contract below BalancedAuto ({balanced_slots})"
    );

    // Verify active conversation KV state was preserved without re-initializing Engine
    assert_eq!(state.step, 4);
    let mut decode_logits = vec![0.0_f32; config.vocab_size];
    decode_step(&engine.model, 5, &mut state, &mut decode_logits)
        .expect("decode step after live pool resize");
    assert_eq!(decode_logits.len(), config.vocab_size);
    assert_eq!(state.step, 5);
}

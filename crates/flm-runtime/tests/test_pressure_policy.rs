// verification-level: V5
//!
//!
//! test
//! Integration tests for memory pressure demotion ladder and thermal concurrency throttling.
#![cfg(test)]

use std::sync::Arc;

use flm_engine::{Engine, SessionState};
use flm_model::ModelConfig;
use flm_runtime::{
    GenerateRequest, LocalBackend, MemoryPressure, PressurePolicyConfig, PressureTarget,
    RuntimeOptions, SessionEntry, SessionId, SessionRegistry, StateTieringConfig, ThermalState,
    TokenEvent, max_allowed_concurrency,
};
use flm_tokenizer::BpeTokenizer;

fn test_model_config() -> Result<ModelConfig, Box<dyn std::error::Error>> {
    let spec = flm_testkit::tiny_model::TinyModelSpec {
        num_layers: 1,
        num_experts: 8,
        hidden_size: 64,
        intermediate_size: 128,
        group_size: 64,
        vocab_size: 1024,
    };
    let json_str = spec.config_json_string();
    let config = ModelConfig::from_json_str(&json_str)?;
    Ok(config)
}

fn create_test_engine() -> Option<Arc<Engine>> {
    let context = match gpu_compute::vulkan::Context::new() {
        Ok(ctx) => Arc::new(ctx),
        Err(err) => {
            tracing::warn!(error = %err, "Vulkan compute context initialization failed");
            return None;
        }
    };
    let config = match test_model_config() {
        Ok(cfg) => cfg,
        Err(err) => {
            tracing::error!(error = %err, "Failed to load test model config");
            return None;
        }
    };
    let tokenizer = Arc::new(BpeTokenizer::dummy());
    match Engine::with_dummy(context, &config, tokenizer) {
        Ok(engine) => Some(Arc::new(engine)),
        Err(err) => {
            tracing::error!(error = %err, "Failed to initialize dummy engine");
            None
        }
    }
}

fn require_test_engine() -> Option<Arc<Engine>> {
    if let Some(engine) = create_test_engine() {
        Some(engine)
    } else {
        assert!(
            !flm_testkit::gpu::require_gpu_env(),
            "Vulkan compute context is required but failed to initialize"
        );
        flm_testkit::gpu::warn_no_gpu();
        None
    }
}

#[test]
fn test_pressure_target_calculation() {
    let base_hot = 4;
    let base_warm = 8;

    let target_normal = PressureTarget::for_pressure(MemoryPressure::Normal, base_hot, base_warm);
    assert_eq!(target_normal.max_hot, 4);
    assert_eq!(target_normal.max_warm, 8);

    let target_mod = PressureTarget::for_pressure(MemoryPressure::Moderate, base_hot, base_warm);
    assert_eq!(target_mod.max_hot, 1);
    assert_eq!(target_mod.max_warm, 8);

    let target_crit = PressureTarget::for_pressure(MemoryPressure::Critical, base_hot, base_warm);
    assert_eq!(target_crit.max_hot, 0);
    assert_eq!(target_crit.max_warm, 0);
}

#[test]
fn test_thermal_concurrency_throttling_calculation() {
    assert_eq!(max_allowed_concurrency(ThermalState::Nominal, 8), 8);
    assert_eq!(max_allowed_concurrency(ThermalState::Fair, 8), 8);
    assert_eq!(max_allowed_concurrency(ThermalState::Serious, 8), 2);
    assert_eq!(max_allowed_concurrency(ThermalState::Critical, 8), 1);
    assert_eq!(max_allowed_concurrency(ThermalState::Critical, 0), 1);
}

#[tokio::test]
async fn test_memory_pressure_registry_demotion_ladder() -> Result<(), Box<dyn std::error::Error>> {
    let cfg = test_model_config()?;
    let temp_dir = tempfile::tempdir()?;
    let tiering_config = StateTieringConfig {
        max_hot_sessions: 4,
        max_warm_sessions: 4,
        max_cold_sessions: 4,
        spill_dir: Some(temp_dir.path().to_path_buf()),
    };
    let mut registry =
        SessionRegistry::new(8, std::time::Duration::from_mins(5)).with_tiering(tiering_config);

    let s1 = SessionId::new("p-sess-1");
    let s2 = SessionId::new("p-sess-2");
    let s3 = SessionId::new("p-sess-3");

    let mut state1 = SessionState::from_config(&cfg);
    state1.token_history = vec![1];
    let mut state2 = SessionState::from_config(&cfg);
    state2.token_history = vec![2];
    let mut state3 = SessionState::from_config(&cfg);
    state3.token_history = vec![3];

    registry.insert_or_update(&s1, state1, vec![0.1f32]);
    registry.insert_or_update(&s2, state2, vec![0.2f32]);
    registry.insert_or_update(&s3, state3, vec![0.3f32]);

    assert_eq!(registry.tier_counts().hot, 3);

    // Apply Moderate Pressure: max_hot should drop to 1
    registry.apply_memory_pressure(MemoryPressure::Moderate);
    let counts_mod = registry.tier_counts();
    assert_eq!(counts_mod.hot, 1);
    assert_eq!(counts_mod.warm, 2);

    // Apply Critical Pressure: all hot and warm demoted to cold/evicted
    registry.apply_memory_pressure(MemoryPressure::Critical);
    let counts_crit = registry.tier_counts();
    assert_eq!(counts_crit.hot, 0);
    assert_eq!(counts_crit.warm, 0);
    assert_eq!(counts_crit.cold, 3);

    Ok(())
}

#[tokio::test]
async fn test_thermal_and_memory_pressure_runtime_controls()
-> Result<(), Box<dyn std::error::Error>> {
    let Some(engine) = require_test_engine() else {
        return Ok(());
    };

    let options = RuntimeOptions {
        pressure_policy: PressurePolicyConfig::default(),
        state_tiering: StateTieringConfig {
            max_hot_sessions: 2,
            max_warm_sessions: 2,
            max_cold_sessions: 2,
            ..Default::default()
        },
        ..RuntimeOptions::default()
    };
    let backend = LocalBackend::from_engine(engine, options)?;

    // Initial stats
    let initial_stats = backend.current_stats();
    assert_eq!(initial_stats.memory_pressure, Some(MemoryPressure::Normal));
    assert_eq!(initial_stats.thermal_state, Some(ThermalState::Nominal));

    // Set thermal state
    backend.set_thermal_state(ThermalState::Serious)?;
    // Sleep briefly to let the control command be processed by the worker thread
    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    let serious_stats = backend.current_stats();
    assert_eq!(serious_stats.thermal_state, Some(ThermalState::Serious));

    // Set memory pressure
    backend.set_memory_pressure(MemoryPressure::Moderate)?;
    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    let moderate_stats = backend.current_stats();
    assert_eq!(
        moderate_stats.memory_pressure,
        Some(MemoryPressure::Moderate)
    );

    // Verify generation works without mutating user sampling parameters
    let req = GenerateRequest {
        prompt: Some("Verify thermal throttling preservation prompt".to_owned()),
        max_tokens: Some(3),
        temperature: 0.7,
        top_p: Some(0.9),
        ..GenerateRequest::default()
    };
    let mut handle = backend.submit(req)?;
    let mut tokens_gen = 0;
    while let Some(ev) = handle.recv().await {
        if let TokenEvent::Delta { .. } = ev {
            tokens_gen += 1;
        }
        if matches!(ev, TokenEvent::Done { .. } | TokenEvent::Failed(_)) {
            break;
        }
    }
    assert_eq!(tokens_gen, 3);

    backend.shutdown();
    Ok(())
}

/// L26.36 (STRM-04): Active leased and active yielding sessions are strictly protected from LRU and pressure eviction.
#[tokio::test]
async fn test_active_leased_and_yielding_sessions_protected_from_pressure_eviction()
-> Result<(), Box<dyn std::error::Error>> {
    let cfg = test_model_config()?;
    let temp_dir = tempfile::tempdir()?;
    let tiering_config = StateTieringConfig {
        max_hot_sessions: 3,
        max_warm_sessions: 3,
        max_cold_sessions: 3,
        spill_dir: Some(temp_dir.path().to_path_buf()),
    };
    let mut registry =
        SessionRegistry::new(4, std::time::Duration::from_millis(50)).with_tiering(tiering_config);

    let s_leased = SessionId::new("leased-sess");
    let s_yield = SessionId::new("yielding-sess");
    let s_idle = SessionId::new("idle-sess");

    let mut st1 = SessionState::from_config(&cfg);
    st1.token_history = vec![1, 10];
    let mut st2 = SessionState::from_config(&cfg);
    st2.token_history = vec![2, 20];
    let mut st3 = SessionState::from_config(&cfg);
    st3.token_history = vec![3, 30];

    registry.insert_or_update(&s_leased, st1, vec![0.1f32]);
    assert!(registry.acquire_lease(&s_leased));

    registry.insert_or_update(&s_yield, st2, vec![0.2f32]);
    registry.register_yield(&s_yield, Some(std::time::Duration::from_secs(10)));

    registry.insert_or_update(&s_idle, st3, vec![0.3f32]);

    // Moderate pressure: max_hot drops to 1, but s_leased and s_yield are protected
    registry.apply_memory_pressure(MemoryPressure::Moderate);
    assert!(registry.get(&s_leased).is_some_and(SessionEntry::is_hot));
    assert!(registry.get(&s_yield).is_some_and(SessionEntry::is_hot));
    // Idle session was demoted to Warm
    assert!(registry.get(&s_idle).is_some_and(SessionEntry::is_warm));

    // Critical pressure: s_idle demoted to Cold, while s_leased and s_yield remain Hot
    registry.apply_memory_pressure(MemoryPressure::Critical);
    assert!(registry.get(&s_leased).is_some_and(SessionEntry::is_hot));
    assert!(registry.get(&s_yield).is_some_and(SessionEntry::is_hot));
    assert!(registry.get(&s_idle).is_some_and(SessionEntry::is_cold));

    // Wait for TTL (50ms) to pass
    tokio::time::sleep(std::time::Duration::from_millis(80)).await;
    let now = std::time::Instant::now();
    let expired_count = registry.evict_expired(now);
    assert_eq!(expired_count, 1);
    assert!(registry.get(&s_leased).is_some());
    assert!(registry.get(&s_yield).is_some());
    assert!(registry.get(&s_idle).is_none());

    // Release lease and clear yield
    registry.release_lease(&s_leased);
    registry.clear_yield(&s_yield);

    // Now under critical pressure, they can be demoted
    registry.apply_memory_pressure(MemoryPressure::Critical);
    assert!(registry.get(&s_leased).is_some_and(SessionEntry::is_cold));
    assert!(registry.get(&s_yield).is_some_and(SessionEntry::is_cold));

    Ok(())
}
